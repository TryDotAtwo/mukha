// One thread owns a continuous path in the prepared cable forest.
// The host schedules parent segments before child segments for substitution
// and reverses that order for elimination.
__global__ void eliminate_segments(
    int32_t begin, int32_t count, const int32_t* segment_ptr, const int32_t* segment_nodes,
    const int32_t* child_ptr, const int32_t* children,
    const double* axial, const double* diag, double* rhs) {
    const int32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= count) return;
    const int32_t segment = begin + offset;
    for (int32_t i = segment_ptr[segment + 1]; i > segment_ptr[segment];) {
        const int32_t node = segment_nodes[--i];
        double value = rhs[node];
        // Keep the original accumulation order, including at a branch.
        for (int32_t k = child_ptr[node]; k < child_ptr[node + 1]; ++k) {
            const int32_t child = children[k];
            value += axial[child] * rhs[child] / diag[child];
        }
        rhs[node] = value;
    }
}

__global__ void substitute_segments(
    int32_t begin, int32_t count, const int32_t* segment_ptr, const int32_t* segment_nodes,
    const int32_t* parent, const double* axial, const double* diag,
    const double* rhs, double* output) {
    const int32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= count) return;
    const int32_t segment = begin + offset;
    for (int32_t i = segment_ptr[segment]; i < segment_ptr[segment + 1]; ++i) {
        const int32_t node = segment_nodes[i], p = parent[node];
        const double drive = p < 0 ? rhs[node] : rhs[node] + axial[node] * output[p];
        output[node] = drive / diag[node];
    }
}
