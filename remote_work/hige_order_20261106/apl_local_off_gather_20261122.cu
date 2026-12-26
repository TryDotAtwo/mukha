// One-owner experimental gather of delayed local release onto point current.
#include "apl_cuda_resident_device.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

struct GatherBinding {
    int32_t device;
    uint32_t n, slots, delay;
    uint64_t k, start_tick;
    void *stream, *rows, *weights, *release_ring, *incoming;
    size_t row_bytes, weight_bytes, ring_bytes, incoming_bytes;
};

namespace {
using apl_resident::need;
using apl_resident::cuda_check;
using apl_resident::driver_check;
using apl_resident::Span;

size_t bytes_for(uint64_t count, size_t width) {
    need(count <= std::numeric_limits<size_t>::max()/width, "gather size overflow");
    return size_t(count)*width;
}
void error_text(char* dst, size_t size, const char* text) {
    if (dst && size) std::snprintf(dst,size,"%s",text);
}
__global__ void gather(uint32_t n, uint64_t k, uint32_t slots, uint32_t delay, uint64_t tick,
                       const int32_t* rows, const double* weights, const double* ring, double* incoming) {
    const uint32_t target = blockIdx.x*blockDim.x + threadIdx.x;
    if (target >= n) return;
    const uint64_t old = (tick % slots + slots - delay) % slots;
    double sum = 0.0;
    for (int32_t edge = rows[target]; edge < rows[target+1]; ++edge)
        sum += weights[edge] * ring[old*k + uint64_t(edge)];
#ifdef APL_LOCAL_TEST_DUPLICATE_RELEASE
    sum += sum;
#endif
    incoming[target] += sum;
}
class Gather {
public:
    GatherBinding b;
    CUcontext context;
    uint64_t next_tick;
    explicit Gather(const GatherBinding& value) : b(value), context(nullptr), next_tick(value.start_tick) {
        need(b.stream && b.stream != reinterpret_cast<void*>(cudaStreamLegacy) &&
             b.stream != reinterpret_cast<void*>(cudaStreamPerThread), "explicit stream required");
        need(b.n && b.k && b.k <= uint64_t(std::numeric_limits<int32_t>::max()) && b.delay &&
             b.slots == b.delay + 1 && b.start_tick < uint64_t(std::numeric_limits<int64_t>::max()) - b.slots &&
             b.k <= std::numeric_limits<uint64_t>::max()/b.slots, "invalid gather dimensions");
        driver_check(cuCtxGetCurrent(&context));
        apl_resident::validate_stream(b.stream,b.device,context);
        const Span spans[] = {
            {b.rows,b.row_bytes,bytes_for(uint64_t(b.n)+1,sizeof(int32_t))},
            {b.weights,b.weight_bytes,bytes_for(b.k,sizeof(double))},
            {b.release_ring,b.ring_bytes,bytes_for(b.k*b.slots,sizeof(double))},
            {b.incoming,b.incoming_bytes,bytes_for(b.n,sizeof(double))}
        };
        for (const auto& span : spans) apl_resident::validate_span(span,b.device,context);
        apl_resident::validate_disjoint(spans,sizeof(spans)/sizeof(spans[0]));
        std::vector<int32_t> rows(uint64_t(b.n)+1);
        std::vector<double> weights(b.k);
        auto stream = reinterpret_cast<cudaStream_t>(b.stream);
        cuda_check(cudaMemcpyAsync(rows.data(),b.rows,spans[0].required,cudaMemcpyDeviceToHost,stream));
        cuda_check(cudaMemcpyAsync(weights.data(),b.weights,spans[1].required,cudaMemcpyDeviceToHost,stream));
        cuda_check(cudaStreamSynchronize(stream)); // configuration boundary
        need(rows[0] == 0 && uint64_t(rows[b.n]) == b.k, "gather row endpoints differ");
        for (uint32_t i=0;i<b.n;++i)
            need(rows[i] >= 0 && rows[i] <= rows[i+1], "invalid gather rows");
        for (double weight : weights) need(std::isfinite(weight), "nonfinite gather weight");
    }
    void enqueue(uint64_t tick) {
        apl_resident::validate_stream(b.stream,b.device,context);
        need(tick == next_tick && tick < uint64_t(std::numeric_limits<int64_t>::max()) - b.slots,
             "invalid gather tick");
        gather<<<(b.n+255)/256,256,0,reinterpret_cast<cudaStream_t>(b.stream)>>>(
            b.n,b.k,b.slots,b.delay,tick,static_cast<const int32_t*>(b.rows),
            static_cast<const double*>(b.weights),static_cast<const double*>(b.release_ring),
            static_cast<double*>(b.incoming));
        cuda_check(cudaGetLastError());
        ++next_tick;
    }
};
}

extern "C" int apl_local_gather_create(const GatherBinding* binding, void** out, char* error, size_t size) {
    try { need(binding && out,"null gather binding"); *out=nullptr;
          auto value=std::make_unique<Gather>(*binding); *out=value.release(); return 0; }
    catch(const std::exception& e) { error_text(error,size,e.what()); return 1; }
}
extern "C" int apl_local_gather_enqueue(void* raw, uint64_t tick, char* error, size_t size) {
    try { need(raw,"null gather"); static_cast<Gather*>(raw)->enqueue(tick); return 0; }
    catch(const std::exception& e) { error_text(error,size,e.what()); return 1; }
}
extern "C" void apl_local_gather_destroy(void* raw) { delete static_cast<Gather*>(raw); }
