// Bounded diagnostic for the small timed contract. Not a full-graph runtime.
// The Python owner provides validated device allocations and one explicit stream.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

struct TimedBuffers {
    int32_t n, forest_n, local_n, slots, delay, refractory;
    double a, b, c, rest, threshold, reset, pa, span, graded_factor;
    double *point_v, *point_g;
    int64_t *ready;
    uint8_t *point_ring, *ordinary, *sensory, *allowed, *spikes;
    double *apl_v, *apl_g, *local_ring;
    double *arrived_point, *arrived_local, *graph, *membrane;
    double *forest_input, *forest_output;
    const int32_t *csr_row, *csr_col, *project_parent, *project_child;
    const double *csr_weight, *project_fraction, *project_rest;
};

__global__ void prepare(TimedBuffers q, int64_t tick, const double* external) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = int(tick % q.slots);
    int old = int((tick + q.slots - q.delay) % q.slots);
#ifdef APL_TIMED_FORCE_WRONG_DELAY
    old = (old + 1) % q.slots;
#endif
    if (i < q.n) {
        q.arrived_point[i] = double(q.point_ring[old*q.n + i]);
        const bool ok = q.ordinary[i] && tick >= q.ready[i];
        q.allowed[i] = uint8_t(ok);
        if (ok) {
            q.point_v[i] = q.rest + q.a * (q.point_v[i] - q.rest) + q.c * q.point_g[i];
            q.point_g[i] *= q.b;
        }
        const uint8_t fired = uint8_t(ok && q.point_v[i] > q.threshold);
        q.spikes[i] = fired;
        q.point_ring[slot*q.n + i] = fired;
    }
    if (i < q.local_n) {
        q.arrived_local[i] = q.local_ring[old*q.local_n + i];
        const double f = q.project_fraction[i];
        const double v = (1.0-f)*q.apl_v[q.project_parent[i]] + f*q.apl_v[q.project_child[i]];
        const double release = fmin(1.0, fmax(0.0, (v-q.project_rest[i])/q.span));
        q.local_ring[slot*q.local_n + i] = release*q.graded_factor;
    }
    if (i < q.forest_n) {
        // IMPORTANT: the current tick sees the old synaptic state.
        q.forest_input[i] = q.apl_g[i]*q.pa + external[i];
    }
}

__global__ void finish(TimedBuffers q, int64_t tick, const double* drive) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < q.n) {
        double ordinary_sum = 0.;
        for (int e = q.csr_row[i]; e < q.csr_row[i+1]; ++e)
            ordinary_sum += q.csr_weight[e] * q.arrived_point[q.csr_col[e]];
        q.graph[i] += ordinary_sum;
        if (q.allowed[i]) {
            q.point_g[i] += q.graph[i];
            q.point_v[i] += drive[i];
        }
        if (q.spikes[i]) {
            q.point_v[i] = q.reset;
            q.point_g[i] = 0.;
            q.ready[i] = tick + (q.sensory[i] ? 0 : q.refractory);
        }
    }
    if (i < q.forest_n) {
        q.apl_g[i] = q.b*q.apl_g[i] + q.membrane[i];
        q.apl_v[i] = q.forest_output[i];
    }
}

static int launch(bool first, const TimedBuffers* q, int64_t tick, const double* input,
                  void* stream, char* error, size_t size) {
    if (!q || !input || !stream || stream == reinterpret_cast<void*>(cudaStreamLegacy) ||
        stream == reinterpret_cast<void*>(cudaStreamPerThread) || tick < 0 || q->n < 1 ||
        q->forest_n < 1 || q->local_n < 1 || q->delay < 1 || q->slots != q->delay + 1) {
        if (error && size) std::snprintf(error, size, "invalid bounded timed launch");
        return 1;
    }
    int largest = q->n > q->forest_n ? q->n : q->forest_n;
    if (q->local_n > largest) largest = q->local_n;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (first) prepare<<<(largest+127)/128,128,0,s>>>(*q,tick,input);
    else finish<<<(largest+127)/128,128,0,s>>>(*q,tick,input);
    cudaError_t code = cudaPeekAtLastError();
    if (code != cudaSuccess) {
        if (error && size) std::snprintf(error, size, "%s", cudaGetErrorString(code));
        return 1;
    }
    return 0;
}

extern "C" int apl_small_timed_prepare(const TimedBuffers* q, int64_t tick, const double* external,
                                       void* stream, char* error, size_t size) {
    return launch(true,q,tick,external,stream,error,size);
}
extern "C" int apl_small_timed_finish(const TimedBuffers* q, int64_t tick, const double* drive,
                                      void* stream, char* error, size_t size) {
    return launch(false,q,tick,drive,stream,error,size);
}
