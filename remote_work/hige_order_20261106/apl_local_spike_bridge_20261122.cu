// Experimental device component: binary APL-owner spikes -> grouped local state.
// It neither advances neurons nor selects graph edges and makes no biological claim.
#include "apl_cuda_resident_device.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

struct BridgeParams { double tx, tc, tm, tr, u0, eta, gain; };
struct BridgeCoefficients { double ax, bc, dm, rr, one_bc, ca, cab; };
struct BridgeState { double x, c, m, r, drive; };
static_assert(sizeof(BridgeParams) == 56 && sizeof(BridgeCoefficients) == 56 && sizeof(BridgeState) == 40);

struct BridgeBinding {
    int32_t device;
    uint32_t n, groups, slots;
    uint64_t k, start_tick;
    double dt;
    void *stream, *parameters, *coefficients, *group_ids, *pre, *teacher, *spikes, *state, *ring, *failure;
    size_t parameter_bytes, coefficient_bytes, group_bytes, pre_bytes, teacher_bytes, spike_bytes, state_bytes,
           ring_bytes, failure_bytes;
};

namespace {
using apl_resident::need;
using apl_resident::cuda_check;
using apl_resident::driver_check;
using apl_resident::Span;

size_t bytes_for(uint64_t count, size_t width) {
    need(count <= std::numeric_limits<size_t>::max() / width, "size overflow");
    return size_t(count) * width;
}

void write_error(char* error, size_t size, const char* message) {
    if (error && size) std::snprintf(error, size, "%s", message);
}

__global__ void update_binary(uint64_t k, uint64_t tick, double dt, const BridgeParams* groups,
    const BridgeCoefficients* coeffs, const uint16_t* ids, const uint32_t* pre, const uint32_t* teacher,
    const uint8_t* spikes, int learning, BridgeState* state, double* emitted, int* failure) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const BridgeParams p = groups[ids[i]];
    const BridgeCoefficients q = coeffs[ids[i]];
    const uint8_t pre_spike = spikes[pre[i]], teacher_spike = spikes[teacher[i]];
    if (pre_spike > 1 || teacher_spike > 1) { atomicExch(failure, 1); return; }
    BridgeState s = state[i];
    if (tick) {
        const double exposure = s.x * (s.c * q.cab + s.drive * (q.ca - q.cab));
        s.m = s.m * q.dm + (learning ? p.eta * exposure : 0.0);
        s.x *= q.ax; s.c = s.c * q.bc + s.drive * q.one_bc; s.r = 1 - (1 - s.r) * q.rr;
    }
    const double pre_value = double(pre_spike), teacher_value = double(teacher_spike);
    const double u = p.u0 * exp(-s.m), release = pre_value * u * s.r;
    s.r -= release; s.x += pre_value; s.drive = (p.gain / dt) * teacher_value;
    emitted[i] = release / p.u0; state[i] = s;
    if (!isfinite(s.x) || !isfinite(s.c) || !isfinite(s.m) || !isfinite(s.r) || !isfinite(s.drive) ||
        s.x < 0 || s.c < 0 || s.m < 0 || s.r < 0 || s.r > 1 || s.drive < 0 ||
        !isfinite(emitted[i]) || emitted[i] < 0 || emitted[i] > 1) atomicExch(failure, 1);
}

class Bridge {
public:
    BridgeBinding b;
    CUcontext context;
    uint64_t next_tick;
    explicit Bridge(const BridgeBinding& value) : b(value), context(nullptr), next_tick(value.start_tick) {
        // Reject special stream handles before even querying the CUDA context.
        need(b.stream != nullptr && b.stream != reinterpret_cast<void*>(cudaStreamLegacy) &&
             b.stream != reinterpret_cast<void*>(cudaStreamPerThread), "explicit non-default stream required");
        need(b.n > 0 && b.k > 0 && b.groups > 0 && b.groups <= 65536 && b.slots >= 2 && b.slots <= 100000 &&
             b.k <= uint64_t(std::numeric_limits<uint32_t>::max()) &&
             b.start_tick <= uint64_t(std::numeric_limits<int64_t>::max()) - b.slots - 1 &&
             std::isfinite(b.dt) && b.dt > 0, "invalid dimensions or time");
        driver_check(cuCtxGetCurrent(&context));
        apl_resident::validate_stream(b.stream, b.device, context);
        need(b.k <= std::numeric_limits<uint64_t>::max() / b.slots, "ring shape overflow");
        const Span spans[] = {
            {b.parameters, b.parameter_bytes, bytes_for(b.groups, sizeof(BridgeParams))},
            {b.coefficients, b.coefficient_bytes, bytes_for(b.groups, sizeof(BridgeCoefficients))},
            {b.group_ids, b.group_bytes, bytes_for(b.k, sizeof(uint16_t))},
            {b.pre, b.pre_bytes, bytes_for(b.k, sizeof(uint32_t))},
            {b.teacher, b.teacher_bytes, bytes_for(b.k, sizeof(uint32_t))},
            {b.spikes, b.spike_bytes, bytes_for(b.n, sizeof(uint8_t))},
            {b.state, b.state_bytes, bytes_for(b.k, sizeof(BridgeState))},
            {b.ring, b.ring_bytes, bytes_for(b.k * b.slots, sizeof(double))},
            {b.failure, b.failure_bytes, sizeof(int)}
        };
        for (const auto& span : spans) apl_resident::validate_span(span, b.device, context);
        apl_resident::validate_disjoint(spans, sizeof(spans) / sizeof(spans[0]));
        std::vector<BridgeParams> parameters(b.groups);
        std::vector<BridgeCoefficients> coefficients(b.groups);
        std::vector<uint16_t> groups(b.k);
        std::vector<uint32_t> pre(b.k), teacher(b.k);
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(b.stream);
        cuda_check(cudaMemcpyAsync(parameters.data(), b.parameters, spans[0].required, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(coefficients.data(), b.coefficients, spans[1].required, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(groups.data(), b.group_ids, spans[2].required, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(pre.data(), b.pre, spans[3].required, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaMemcpyAsync(teacher.data(), b.teacher, spans[4].required, cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream)); // configuration boundary only
        for (uint32_t i = 0; i < b.groups; ++i) {
            const auto p = parameters[i]; const auto q = coefficients[i];
            const double v[] = {p.tx,p.tc,p.tm,p.tr,p.u0,p.eta,p.gain,q.ax,q.bc,q.dm,q.rr,q.one_bc,q.ca,q.cab};
            for (double x : v) need(std::isfinite(x), "nonfinite group configuration");
            need(p.tx > 0 && p.tc > 0 && p.tm > 0 && p.tr > 0 && p.u0 > 0 && p.u0 < 1 &&
                 p.eta >= 0 && p.gain >= 0 && std::isfinite(p.gain / b.dt), "invalid group configuration");
        }
        for (uint64_t i = 0; i < b.k; ++i)
            need(groups[i] < b.groups && pre[i] < b.n && teacher[i] < b.n, "invalid group or neuron index");
    }

    void enqueue(uint64_t tick, int learning) {
        apl_resident::validate_stream(b.stream, b.device, context);
        need(tick == next_tick && tick < uint64_t(std::numeric_limits<int64_t>::max()) - b.slots - 1 &&
             (learning == 0 || learning == 1), "invalid tick or induction flag");
        const uint64_t slot = tick % b.slots;
        update_binary<<<unsigned((b.k + 255) / 256), 256, 0, reinterpret_cast<cudaStream_t>(b.stream)>>>(
            b.k, tick, b.dt, static_cast<const BridgeParams*>(b.parameters),
            static_cast<const BridgeCoefficients*>(b.coefficients), static_cast<const uint16_t*>(b.group_ids),
            static_cast<const uint32_t*>(b.pre), static_cast<const uint32_t*>(b.teacher),
            static_cast<const uint8_t*>(b.spikes), learning, static_cast<BridgeState*>(b.state),
            static_cast<double*>(b.ring) + slot * b.k, static_cast<int*>(b.failure));
        cuda_check(cudaGetLastError());
        ++next_tick; // enqueue order only; owner publishes after checking the failure flag
    }
};
}

extern "C" int apl_local_bridge_create(const BridgeBinding* binding, void** out, char* error, size_t error_size) {
    try {
        need(binding && out, "null binding or output");
        *out = nullptr;
        auto owner = std::make_unique<Bridge>(*binding);
        *out = owner.release();
        return 0;
    } catch (const std::exception& e) { write_error(error, error_size, e.what()); return 1; }
}

extern "C" int apl_local_bridge_enqueue(void* raw, uint64_t tick, int learning, char* error, size_t error_size) {
    try {
        need(raw != nullptr, "null owner");
        static_cast<Bridge*>(raw)->enqueue(tick, learning);
        return 0;
    } catch (const std::exception& e) { write_error(error, error_size, e.what()); return 1; }
}

extern "C" void apl_local_bridge_destroy(void* raw) { delete static_cast<Bridge*>(raw); }
