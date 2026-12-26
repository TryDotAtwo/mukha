// Deterministic static contact routing; no temporal, CSR or biological model.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>
#include "apl_cuda_resident_device.h"

static_assert(sizeof(int32_t) == 4, "route index width");
static_assert(sizeof(double) == 8, "route value width");

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
size_t mul(size_t a, size_t b) {
    require(b == 0 || a <= std::numeric_limits<size_t>::max() / b, "size overflow");
    return a*b;
}
size_t add(size_t a, size_t b) {
    require(a <= std::numeric_limits<size_t>::max() - b, "size overflow");
    return a+b;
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
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Stream { cudaStream_t p = nullptr; ~Stream() { if (p) cudaStreamDestroy(p); } };
struct Graph { cudaGraph_t p = nullptr; ~Graph() { if (p) cudaGraphDestroy(p); } };
struct Executable { cudaGraphExec_t p = nullptr; ~Executable() { if (p) cudaGraphExecDestroy(p); } };

__global__ void contributions(int32_t c, const int32_t* source, const double* weight,
                              const double* point, const double* local, double* contribution) {
    int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < c) {
        int32_t src = source[row];
        double signal = src >= 0 ? point[src] : local[-int64_t(src) - 1];
        contribution[row] = weight[row] * signal;
    }
}
// Separate from the old host-facing graph so the red build damages only the
// new path. This diagnostic switch is never enabled in a green build.
__global__ void contributions_resident(int32_t c, const int32_t* source, const double* weight,
                                       const double* point, const double* local, double* contribution) {
    int32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < c) {
        int32_t src = source[row];
        double signal = src >= 0 ? point[src] : local[-int64_t(src) - 1];
#ifdef APL_RESIDENT_FORCE_BAD_ROUTE
        contribution[row] = 0. * signal;
#else
        contribution[row] = weight[row] * signal;
#endif
    }
}
__global__ void reduce_graph(int32_t n, const int32_t* ptr, const int32_t* rows,
                             const double* contribution, double* output) {
    int32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < n) {
        double value = 0.;
        for (int32_t k = ptr[node]; k < ptr[node + 1]; ++k) value += contribution[rows[k]];
        output[node] = value;
    }
}
__global__ void reduce_forest(int32_t n, const int32_t* parent_ptr, const int32_t* parent_rows,
                              const int32_t* child_ptr, const int32_t* child_rows,
                              const double* fraction, const double* contribution, double* output) {
    int32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < n) {
        double p = 0., c = 0.;
        for (int32_t k = parent_ptr[node]; k < parent_ptr[node + 1]; ++k) {
            int32_t row = parent_rows[k];
            p += (1. - fraction[row]) * contribution[row];
        }
        for (int32_t k = child_ptr[node]; k < child_ptr[node + 1]; ++k) {
            int32_t row = child_rows[k];
            c += fraction[row] * contribution[row];
        }
        output[node] = p + c;
    }
}

void check_groups(int32_t bins, int32_t count, int32_t c, const int32_t* ptr,
                  const int32_t* rows, std::vector<int32_t>& seen) {
    require(ptr && (count == 0 || rows), "missing target buffers");
    require(ptr[0] == 0 && ptr[bins] == count, "target count mismatch");
    for (int32_t node = 0; node < bins; ++node) {
        require(ptr[node] >= 0 && ptr[node] <= ptr[node+1] && ptr[node+1] <= count, "invalid target offsets");
        int32_t prev = -1;
        for (int32_t k = ptr[node]; k < ptr[node+1]; ++k) {
            int32_t row = rows[k];
            require(row >= 0 && row < c && row > prev && ++seen[row] == 1, "invalid target row or order");
            prev = row;
        }
    }
}
void validate(int32_t n, int32_t f, int32_t c, int32_t l, int32_t co, int32_t cf,
              const int32_t* source, const int32_t* graph_ptr, const int32_t* graph_rows,
              const int32_t* parent_ptr, const int32_t* parent_rows, const int32_t* child_ptr,
              const int32_t* child_rows, const double* weight, const double* fraction) {
    require(n > 0 && n <= 200000 && f > 0 && f <= 200000 && c > 0 && c <= 1000000 &&
            l >= 0 && l <= 1000000 && co >= 0 && cf >= 0 && int64_t(co)+cf == c,
            "contact capacity exceeded");
    require(source && weight && fraction, "null contact input");
    for (int32_t row = 0; row < c; ++row) {
        int32_t src = source[row];
        require(src >= 0 ? src < n : (-int64_t(src)-1) < l, "source index out of range");
        require(std::isfinite(weight[row]) && std::isfinite(fraction[row]) &&
                fraction[row] >= 0. && fraction[row] <= 1., "invalid contact coefficient");
    }
    std::vector<int32_t> a(size_t(c), 0), p(size_t(c), 0), q(size_t(c), 0);
    check_groups(n, co, c, graph_ptr, graph_rows, a);
    check_groups(f, cf, c, parent_ptr, parent_rows, p);
    check_groups(f, cf, c, child_ptr, child_rows, q);
    for (int32_t row = 0; row < c; ++row)
        require((a[row] == 1 && p[row] == 0 && q[row] == 0) ||
                (a[row] == 0 && p[row] == 1 && q[row] == 1), "contact has no unique target owner");
}

struct Router {
    int32_t n, f, c, l;
    bool poisoned = false;
    bool resident_bound = false, resident_in_flight = false;
    int owner_device = -1;
    CUcontext owner_context = nullptr;
    cudaStream_t resident_stream = nullptr;
    const double *resident_point = nullptr, *resident_local = nullptr;
    double *resident_graph = nullptr, *resident_forest = nullptr;
    Buffer<int32_t> source, graph_ptr, graph_rows, parent_ptr, parent_rows, child_ptr, child_rows;
    Buffer<double> weight, fraction, contribution, point, local, graph_out, forest_out;
    Stream stream;
    Graph graph;
    Executable executable;

    Router(int32_t n_, int32_t f_, int32_t c_, int32_t l_, int32_t co, int32_t cf,
           const int32_t* h_source, const int32_t* h_gp, const int32_t* h_gr,
           const int32_t* h_pp, const int32_t* h_pr, const int32_t* h_cp, const int32_t* h_cr,
           const double* h_w, const double* h_frac) : n(n_), f(f_), c(c_), l(l_) {
        validate(n, f, c, l, co, cf, h_source, h_gp, h_gr, h_pp, h_pr, h_cp, h_cr, h_w, h_frac);
        size_t needed = 0;
        auto account = [&](size_t count, size_t width) { needed = add(needed, mul(std::max<size_t>(count, 1), width)); };
        account(c, 4); account(size_t(n)+1, 4); account(co, 4);
        account(size_t(f)+1, 4); account(cf, 4); account(size_t(f)+1, 4); account(cf, 4);
        account(c, 8); account(c, 8); account(c, 8); account(n, 8); account(l, 8); account(n, 8); account(f, 8);
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        require(free_bytes >= add(needed, size_t(512)*1024*1024), "insufficient GPU memory and reserve");
        source.allocate(c); graph_ptr.allocate(size_t(n)+1); graph_rows.allocate(co);
        parent_ptr.allocate(size_t(f)+1); parent_rows.allocate(cf); child_ptr.allocate(size_t(f)+1); child_rows.allocate(cf);
        weight.allocate(c); fraction.allocate(c); contribution.allocate(c); point.allocate(n); local.allocate(l);
        graph_out.allocate(n); forest_out.allocate(f);
        source.upload(h_source, c); graph_ptr.upload(h_gp, size_t(n)+1); graph_rows.upload(h_gr, co);
        parent_ptr.upload(h_pp, size_t(f)+1); parent_rows.upload(h_pr, cf);
        child_ptr.upload(h_cp, size_t(f)+1); child_rows.upload(h_cr, cf);
        weight.upload(h_w, c); fraction.upload(h_frac, c);
        check(cudaGetDevice(&owner_device));
        apl_resident::driver_check(cuCtxGetCurrent(&owner_context));
        require(owner_context != nullptr, "missing CUDA context");
        check(cudaStreamCreateWithFlags(&stream.p, cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream.p, cudaStreamCaptureModeThreadLocal));
        contributions<<<(c+255)/256, 256, 0, stream.p>>>(c, source.p, weight.p, point.p, local.p, contribution.p);
        check(cudaPeekAtLastError());
        reduce_graph<<<(n+255)/256, 256, 0, stream.p>>>(n, graph_ptr.p, graph_rows.p, contribution.p, graph_out.p);
        check(cudaPeekAtLastError());
        reduce_forest<<<(f+255)/256, 256, 0, stream.p>>>(f, parent_ptr.p, parent_rows.p, child_ptr.p,
                                                           child_rows.p, fraction.p, contribution.p, forest_out.p);
        check(cudaPeekAtLastError());
        check(cudaStreamEndCapture(stream.p, &graph.p));
        check(cudaGraphInstantiate(&executable.p, graph.p, nullptr, nullptr, 0));
    }
    ~Router() {
        // Caller retains the stream and device allocations until destruction.
        if (resident_in_flight && resident_stream) (void)cudaStreamSynchronize(resident_stream);
    }
    void run(const double* h_point, const double* h_local, double* h_graph, double* h_forest) {
        require(!poisoned, "router poisoned by earlier device failure");
        require(!resident_bound, "host route unavailable after device binding");
        require(h_point && (l == 0 || h_local) && h_graph && h_forest, "invalid route buffers");
        poisoned = true;
        check(cudaMemcpyAsync(point.p, h_point, mul(n, sizeof(double)), cudaMemcpyHostToDevice, stream.p));
        if (l) check(cudaMemcpyAsync(local.p, h_local, mul(l, sizeof(double)), cudaMemcpyHostToDevice, stream.p));
        check(cudaGraphLaunch(executable.p, stream.p));
        check(cudaMemcpyAsync(h_graph, graph_out.p, mul(n, sizeof(double)), cudaMemcpyDeviceToHost, stream.p));
        check(cudaMemcpyAsync(h_forest, forest_out.p, mul(f, sizeof(double)), cudaMemcpyDeviceToHost, stream.p));
        check(cudaStreamSynchronize(stream.p));
        poisoned = false;
    }
    void bind_device(const double* p, size_t p_bytes, const double* lptr, size_t l_bytes,
                     double* g, size_t g_bytes, double* fptr, size_t f_bytes, void* raw_stream) {
        require(!poisoned && !resident_bound, "router cannot be bound");
        apl_resident::validate_stream(raw_stream, owner_device, owner_context);
        const apl_resident::Span spans[] = {
            {p, p_bytes, mul(n, sizeof(double))}, {lptr, l_bytes, mul(l, sizeof(double))},
            {g, g_bytes, mul(n, sizeof(double))}, {fptr, f_bytes, mul(f, sizeof(double))}
        };
        for (const auto& span : spans) apl_resident::validate_span(span, owner_device, owner_context);
        apl_resident::validate_disjoint(spans, 4);
        resident_point = p; resident_local = lptr; resident_graph = g; resident_forest = fptr;
        resident_stream = reinterpret_cast<cudaStream_t>(raw_stream);
        resident_bound = true;
    }
    void enqueue_device() {
        require(resident_bound && !poisoned, "router is unbound or poisoned");
        apl_resident::validate_owner(owner_device, owner_context);
        resident_in_flight = true;
        try {
            contributions_resident<<<(c+255)/256, 256, 0, resident_stream>>>(
                c, source.p, weight.p, resident_point, resident_local, contribution.p);
            check(cudaGetLastError());
            reduce_graph<<<(n+255)/256, 256, 0, resident_stream>>>(
                n, graph_ptr.p, graph_rows.p, contribution.p, resident_graph);
            check(cudaGetLastError());
            reduce_forest<<<(f+255)/256, 256, 0, resident_stream>>>(
                f, parent_ptr.p, parent_rows.p, child_ptr.p, child_rows.p,
                fraction.p, contribution.p, resident_forest);
            check(cudaGetLastError());
        } catch (...) {
            poisoned = true;
            throw;
        }
    }
    void finish_device() {
        require(resident_bound, "router is not bound");
        apl_resident::validate_owner(owner_device, owner_context);
        cudaError_t status = cudaStreamSynchronize(resident_stream);
        resident_in_flight = false;
        if (status != cudaSuccess) { poisoned = true; check(status); }
        require(!poisoned, "router poisoned by earlier device failure");
    }
};

void message(char* error, size_t size, const char* what) {
    if (error && size) std::snprintf(error, size, "%s", what ? what : "unknown failure");
}
} // namespace

extern "C" void* apl_route_create(int32_t n, int32_t f, int32_t c, int32_t l, int32_t co, int32_t cf,
    const int32_t* source, const int32_t* graph_ptr, const int32_t* graph_rows,
    const int32_t* parent_ptr, const int32_t* parent_rows, const int32_t* child_ptr, const int32_t* child_rows,
    const double* weight, const double* fraction, char* error, size_t error_size) {
    try {
        return new Router(n, f, c, l, co, cf, source, graph_ptr, graph_rows, parent_ptr, parent_rows,
                          child_ptr, child_rows, weight, fraction);
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return nullptr;
    } catch (...) {
        message(error, error_size, "unknown exception"); return nullptr;
    }
}
extern "C" int apl_route_run(void* handle, const double* point, const double* local, double* graph,
                              double* forest, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null route handle");
        static_cast<Router*>(handle)->run(point, local, graph, forest); return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" int apl_route_bind_device(void* handle,
    const double* point, size_t point_bytes, const double* local, size_t local_bytes,
    double* graph, size_t graph_bytes, double* forest, size_t forest_bytes,
    void* stream, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null route handle");
        static_cast<Router*>(handle)->bind_device(point, point_bytes, local, local_bytes,
                                                  graph, graph_bytes, forest, forest_bytes, stream);
        return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" int apl_route_enqueue_device(void* handle, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null route handle");
        static_cast<Router*>(handle)->enqueue_device(); return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" int apl_route_finish_device(void* handle, char* error, size_t error_size) {
    try {
        require(handle != nullptr, "null route handle");
        static_cast<Router*>(handle)->finish_device(); return 0;
    } catch (const std::exception& e) {
        message(error, error_size, e.what()); return 1;
    } catch (...) {
        message(error, error_size, "unknown exception"); return 1;
    }
}
extern "C" void apl_route_destroy(void* handle) { delete static_cast<Router*>(handle); }
