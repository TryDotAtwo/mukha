// Fixed, passive Hines-forest CUDA slice. This is not a full network runtime.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "apl_cuda_resident_device.h"

static_assert(sizeof(int32_t) == 4, "forest indices require 32 bits");
static_assert(sizeof(double) == 8, "forest values require 64 bits");

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void require(bool value, const char* why) {
    if (!value) throw std::runtime_error(why);
}
size_t mul(size_t a, size_t b) {
    require(b == 0 || a <= std::numeric_limits<size_t>::max() / b, "size overflow");
    return a * b;
}
size_t add(size_t a, size_t b) {
    require(a <= std::numeric_limits<size_t>::max() - b, "size overflow");
    return a + b;
}
template<typename T> struct Buffer {
    T* p = nullptr;
    void allocate(size_t count) {
        require(!p, "buffer already allocated");
        check(cudaMalloc(reinterpret_cast<void**>(&p), mul(std::max<size_t>(count, 1), sizeof(T))));
    }
    void upload(const T* src, size_t count) {
        if (count) check(cudaMemcpy(p, src, mul(count, sizeof(T)), cudaMemcpyHostToDevice));
    }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer() = default;
};
struct Stream {
    cudaStream_t p = nullptr;
    ~Stream() { if (p) cudaStreamDestroy(p); }
};
struct Graph {
    cudaGraph_t p = nullptr;
    ~Graph() { if (p) cudaGraphDestroy(p); }
};
struct Executable {
    cudaGraphExec_t p = nullptr;
    ~Executable() { if (p) cudaGraphExecDestroy(p); }
};

__global__ void make_rhs(int32_t n, const int32_t* tick, const double* old,
                         const double* current, const double* cdt, const double* leak,
                         const double* rest, double* rhs) {
    const int32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < n) {
        const size_t k = size_t(*tick) * size_t(n) + size_t(node);
        rhs[node] = (cdt[node] * old[k] + leak[node] * rest[node]) + current[k];
    }
}
// The resident interface is a single right-hand side with externally owned
// contiguous input/output. The red build deliberately damages only this path.
__global__ void make_rhs_resident(int32_t n, const double* old, const double* current,
                                  const double* cdt, const double* leak, const double* rest, double* rhs) {
    const int32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < n) {
#ifdef APL_RESIDENT_FORCE_BAD_FOREST
        rhs[node] = 0. * old[node];
#else
        rhs[node] = (cdt[node] * old[node] + leak[node] * rest[node]) + current[node];
#endif
    }
}
__global__ void eliminate(int32_t begin, int32_t count, const int32_t* nodes,
                          const int32_t* child_ptr, const int32_t* children,
                          const double* axial, const double* diag, double* rhs) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int32_t parent = nodes[begin + i];
        double value = rhs[parent];
        for (int32_t k = child_ptr[parent]; k < child_ptr[parent + 1]; ++k) {
            const int32_t child = children[k];
            value += axial[child] * rhs[child] / diag[child];
        }
        rhs[parent] = value;
    }
}
__global__ void substitute(int32_t n, int32_t begin, int32_t count, const int32_t* tick,
                           const int32_t* nodes, const int32_t* parent, const double* axial,
                           const double* diag, const double* rhs, double* output) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int32_t node = nodes[begin + i], p = parent[node];
        const size_t base = size_t(*tick) * size_t(n);
        const double drive = p < 0 ? rhs[node] : rhs[node] + axial[node] * output[base + size_t(p)];
        output[base + size_t(node)] = drive / diag[node];
    }
}
__global__ void substitute_resident(int32_t begin, int32_t count, const int32_t* nodes,
                                    const int32_t* parent, const double* axial, const double* diag,
                                    const double* rhs, double* output) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int32_t node = nodes[begin + i], p = parent[node];
        const double drive = p < 0 ? rhs[node] : rhs[node] + axial[node] * output[p];
        output[node] = drive / diag[node];
    }
}
__global__ void increment(int32_t* tick) { if (!blockIdx.x && !threadIdx.x) ++*tick; }

void validate(int32_t n, int32_t edges, int32_t levels, int32_t capacity,
              const int32_t* parent, const int32_t* child_ptr, const int32_t* children,
              const int32_t* nodes, const int32_t* level_ptr, const double* axial,
              const double* diag, const double* cdt, const double* leak, const double* rest) {
    require(n > 0 && n <= 200000 && edges >= 0 && edges < n && levels >= 1 && levels <= 4097 &&
            capacity >= 1 && capacity <= 128, "forest capacity exceeded");
    require(parent && child_ptr && nodes && level_ptr && axial && diag && cdt && leak && rest &&
            (edges == 0 || children), "null forest input");
    require(child_ptr[0] == 0 && child_ptr[n] == edges && level_ptr[0] == 0 && level_ptr[levels] == n,
            "forest offsets differ from capacity");
    std::vector<int32_t> depth(size_t(n), -1), child_seen(size_t(n), 0);
    for (int32_t level = 0; level < levels; ++level) {
        require(level_ptr[level] >= 0 && level_ptr[level] < level_ptr[level + 1] &&
                level_ptr[level + 1] <= n, "invalid level offsets");
        for (int32_t k = level_ptr[level]; k < level_ptr[level + 1]; ++k) {
            int32_t node = nodes[k];
            require(node >= 0 && node < n && depth[node] == -1, "invalid or duplicate level node");
            depth[node] = level;
        }
    }
    int32_t roots = 0;
    for (int32_t node = 0; node < n; ++node) {
        int32_t p = parent[node];
        require(p >= -1 && p < n && p != node, "invalid parent");
        require(std::isfinite(axial[node]) && axial[node] >= 0. && std::isfinite(diag[node]) &&
                diag[node] > 0. && std::isfinite(cdt[node]) && cdt[node] > 0. &&
                std::isfinite(leak[node]) && leak[node] >= 0. && std::isfinite(rest[node]),
                "invalid forest coefficient");
        if (p == -1) {
            ++roots;
            require(depth[node] == 0 && axial[node] == 0., "invalid root");
        } else {
            require(depth[node] == depth[p] + 1, "invalid parent depth");
        }
        require(child_ptr[node] >= 0 && child_ptr[node] <= child_ptr[node + 1] && child_ptr[node + 1] <= edges,
                "invalid children offsets");
        for (int32_t k = child_ptr[node]; k < child_ptr[node + 1]; ++k) {
            int32_t child = children[k];
            require(child >= 0 && child < n && parent[child] == node && ++child_seen[child] == 1,
                    "invalid or duplicate child");
        }
    }
    require(roots == n - edges, "invalid root count");
    for (int32_t node = 0; node < n; ++node)
        require(child_seen[node] == (parent[node] < 0 ? 0 : 1), "missing child");
}

struct Forest {
    int32_t n, capacity, levels;
    bool poisoned = false;
    bool resident_bound = false, resident_in_flight = false;
    int owner_device = -1;
    CUcontext owner_context = nullptr;
    cudaStream_t resident_stream = nullptr;
    const double *resident_old = nullptr, *resident_current = nullptr;
    double* resident_output = nullptr;
    std::vector<int32_t> resident_level_ptr;
    Buffer<int32_t> parent, child_ptr, children, nodes, tick;
    Buffer<double> axial, diag, cdt, leak, rest, rhs, old, current, output;
    Stream stream;
    Graph graph;
    Executable executable;

    Forest(int32_t count, int32_t edges, int32_t level_count, int32_t cap,
           const int32_t* h_parent, const int32_t* h_child_ptr, const int32_t* h_children,
           const int32_t* h_nodes, const int32_t* h_level_ptr, const double* h_axial,
           const double* h_diag, const double* h_cdt, const double* h_leak, const double* h_rest)
        : n(count), capacity(cap), levels(level_count) {
        validate(n, edges, levels, capacity, h_parent, h_child_ptr, h_children, h_nodes, h_level_ptr,
                 h_axial, h_diag, h_cdt, h_leak, h_rest);
        resident_level_ptr.assign(h_level_ptr, h_level_ptr + levels + 1);
        size_t needed = 0;
        auto account = [&](size_t count_, size_t width) { needed = add(needed, mul(std::max<size_t>(count_, 1), width)); };
        account(n, 4); account(size_t(n) + 1, 4); account(edges, 4); account(n, 4); account(1, 4);
        for (int i = 0; i < 6; ++i) account(n, 8); // five immutable coefficients and rhs
        for (int i = 0; i < 3; ++i) account(mul(n, capacity), 8);
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        require(free_bytes >= add(needed, size_t(512) * 1024 * 1024), "insufficient GPU memory and reserve");
        parent.allocate(n); child_ptr.allocate(size_t(n) + 1); children.allocate(edges); nodes.allocate(n); tick.allocate(1);
        axial.allocate(n); diag.allocate(n); cdt.allocate(n); leak.allocate(n); rest.allocate(n); rhs.allocate(n);
        old.allocate(mul(n, capacity)); current.allocate(mul(n, capacity)); output.allocate(mul(n, capacity));
        parent.upload(h_parent, n); child_ptr.upload(h_child_ptr, size_t(n) + 1); children.upload(h_children, edges);
        nodes.upload(h_nodes, n); axial.upload(h_axial, n); diag.upload(h_diag, n); cdt.upload(h_cdt, n);
        leak.upload(h_leak, n); rest.upload(h_rest, n);
        check(cudaGetDevice(&owner_device));
        apl_resident::driver_check(cuCtxGetCurrent(&owner_context));
        require(owner_context != nullptr, "missing CUDA context");
        check(cudaStreamCreateWithFlags(&stream.p, cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream.p, cudaStreamCaptureModeThreadLocal));
        make_rhs<<<(n + 255) / 256, 256, 0, stream.p>>>(n, tick.p, old.p, current.p, cdt.p, leak.p, rest.p, rhs.p);
        check(cudaPeekAtLastError());
        for (int32_t d = levels - 2; d >= 0; --d) {
            int32_t begin = h_level_ptr[d], count_ = h_level_ptr[d + 1] - begin;
            eliminate<<<(count_ + 255) / 256, 256, 0, stream.p>>>(begin, count_, nodes.p, child_ptr.p,
                                                                   children.p, axial.p, diag.p, rhs.p);
            check(cudaPeekAtLastError());
        }
        for (int32_t d = 0; d < levels; ++d) {
            int32_t begin = h_level_ptr[d], count_ = h_level_ptr[d + 1] - begin;
            substitute<<<(count_ + 255) / 256, 256, 0, stream.p>>>(n, begin, count_, tick.p, nodes.p,
                                                                    parent.p, axial.p, diag.p, rhs.p, output.p);
            check(cudaPeekAtLastError());
        }
        increment<<<1, 1, 0, stream.p>>>(tick.p);
        check(cudaPeekAtLastError());
        check(cudaStreamEndCapture(stream.p, &graph.p));
        check(cudaGraphInstantiate(&executable.p, graph.p, nullptr, nullptr, 0));
    }

    ~Forest() {
        // Caller retains the stream and device allocations until destruction.
        if (resident_in_flight && resident_stream) (void)cudaStreamSynchronize(resident_stream);
    }

    void run(int32_t steps, const double* h_old, const double* h_current, double* h_output) {
        require(!poisoned, "forest poisoned by earlier device failure");
        require(!resident_bound, "host forest API unavailable after device binding");
        require(steps >= 1 && steps <= capacity && h_old && h_current && h_output, "invalid run arguments");
        size_t bytes = mul(mul(size_t(n), size_t(steps)), sizeof(double));
        poisoned = true;
        check(cudaMemcpyAsync(old.p, h_old, bytes, cudaMemcpyHostToDevice, stream.p));
        check(cudaMemcpyAsync(current.p, h_current, bytes, cudaMemcpyHostToDevice, stream.p));
        check(cudaMemsetAsync(tick.p, 0, sizeof(int32_t), stream.p));
        for (int32_t i = 0; i < steps; ++i) check(cudaGraphLaunch(executable.p, stream.p));
        check(cudaMemcpyAsync(h_output, output.p, bytes, cudaMemcpyDeviceToHost, stream.p));
        check(cudaStreamSynchronize(stream.p));
        poisoned = false;
    }
    void bind_device(const double* old_ptr, size_t old_bytes, const double* current_ptr, size_t current_bytes,
                     double* output_ptr, size_t output_bytes, void* raw_stream) {
        require(!poisoned && !resident_bound, "forest cannot be bound");
        apl_resident::validate_stream(raw_stream, owner_device, owner_context);
        const size_t bytes = mul(n, sizeof(double));
        const apl_resident::Span spans[] = {{old_ptr, old_bytes, bytes}, {current_ptr, current_bytes, bytes},
                                             {output_ptr, output_bytes, bytes}};
        for (const auto& span : spans) apl_resident::validate_span(span, owner_device, owner_context);
        apl_resident::validate_disjoint(spans, 3);
        resident_old = old_ptr; resident_current = current_ptr; resident_output = output_ptr;
        resident_stream = reinterpret_cast<cudaStream_t>(raw_stream);
        resident_bound = true;
    }
    void enqueue_device() {
        require(resident_bound && !poisoned, "forest is unbound or poisoned");
        apl_resident::validate_owner(owner_device, owner_context);
        resident_in_flight = true;
        try {
            make_rhs_resident<<<(n + 255) / 256, 256, 0, resident_stream>>>(
                n, resident_old, resident_current, cdt.p, leak.p, rest.p, rhs.p);
            check(cudaGetLastError());
            for (int32_t d = levels - 2; d >= 0; --d) {
                int32_t begin = resident_level_ptr[d], count_ = resident_level_ptr[d + 1] - begin;
                eliminate<<<(count_ + 255) / 256, 256, 0, resident_stream>>>(
                    begin, count_, nodes.p, child_ptr.p, children.p, axial.p, diag.p, rhs.p);
                check(cudaGetLastError());
            }
            for (int32_t d = 0; d < levels; ++d) {
                int32_t begin = resident_level_ptr[d], count_ = resident_level_ptr[d + 1] - begin;
                substitute_resident<<<(count_ + 255) / 256, 256, 0, resident_stream>>>(
                    begin, count_, nodes.p, parent.p, axial.p, diag.p, rhs.p, resident_output);
                check(cudaGetLastError());
            }
        } catch (...) {
            poisoned = true;
            throw;
        }
    }
    void finish_device() {
        require(resident_bound, "forest is not bound");
        apl_resident::validate_owner(owner_device, owner_context);
        cudaError_t status = cudaStreamSynchronize(resident_stream);
        resident_in_flight = false;
        if (status != cudaSuccess) { poisoned = true; check(status); }
        require(!poisoned, "forest poisoned by earlier device failure");
    }
};

void message(char* error, size_t size, const char* what) {
    if (error && size) std::snprintf(error, size, "%s", what ? what : "unknown failure");
}
} // namespace

extern "C" void* apl_forest_create(int32_t n, int32_t edges, int32_t levels, int32_t capacity,
    const int32_t* parent, const int32_t* child_ptr, const int32_t* children,
    const int32_t* nodes, const int32_t* level_ptr, const double* axial, const double* diag,
    const double* cdt, const double* leak, const double* rest, char* error, size_t error_size) {
    try {
        return new Forest(n, edges, levels, capacity, parent, child_ptr, children, nodes, level_ptr,
                          axial, diag, cdt, leak, rest);
    } catch (const std::exception& e) {
        message(error, error_size, e.what());
        return nullptr;
    } catch (...) {
        message(error, error_size, "unknown exception");
        return nullptr;
    }
}
extern "C" int apl_forest_run(void* handle, int32_t steps, const double* old, const double* current,
                               double* output, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null forest handle");
        static_cast<Forest*>(handle)->run(steps, old, current, output);
        return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what());
        return 1;
    } catch (...) {
        message(error, error_size, "unknown exception");
        return 1;
    }
}
extern "C" int apl_forest_bind_device(void* handle,
    const double* old, size_t old_bytes, const double* current, size_t current_bytes,
    double* output, size_t output_bytes, void* stream, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null forest handle");
        static_cast<Forest*>(handle)->bind_device(old, old_bytes, current, current_bytes,
                                                  output, output_bytes, stream);
        return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" int apl_forest_enqueue_device(void* handle, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null forest handle");
        static_cast<Forest*>(handle)->enqueue_device(); return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" int apl_forest_finish_device(void* handle, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null forest handle");
        static_cast<Forest*>(handle)->finish_device(); return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" void apl_forest_destroy(void* handle) { delete static_cast<Forest*>(handle); }
