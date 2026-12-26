
__global__ void mark_ordinary_targets(TimedBuffers q, const int32_t* source_starts,
                                      const int32_t* source_targets, int32_t* touched) {
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % 32;
    const int base = source - lane;
    unsigned active = __ballot_sync(0xffffffffu, source < q.n && q.arrived_point[source] != 0.);
    while (active) {
        const int active_source = base + __ffs(active) - 1;
        const unsigned end = source_starts[active_source + 1];
        // One warp follows the outgoing edges of each active source in its tile.
        for (unsigned e = unsigned(source_starts[active_source]) + lane; e < end; e += 32)
            atomicExch(touched + source_targets[e], 1);
        active &= active - 1;
    }
}
