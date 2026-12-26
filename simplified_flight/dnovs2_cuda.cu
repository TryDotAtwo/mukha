// Apply the CPU graded DNOVS2 step to the voltage left by the timed finish.
// A fired cell has already been reset, which discards the graded update.
extern "C" __global__ void dnovs2_after_finish(
    double* voltage, const unsigned char* eligible, const unsigned char* spikes,
    int index, double rest, double q, double tonic, double motion, double leak) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && eligible[index] && !spikes[index]) {
        const double prior = voltage[index] - rest;
        voltage[index] = rest + (q * prior + tonic + motion) / leak;
    }
}
