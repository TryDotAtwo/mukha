using int64_t = long long;

extern "C" __global__ void joint_t4(
    int64_t count, const int64_t* targets, const double* glu_rate, const double* ach_rate,
    double cap_pf, double leak_ns, double leak_mv, double glu_mv, double ach_mv, double dt,
    double current_pa, double* voltage, int* failure
) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t target = targets[i];
    const double old = voltage[target];
    const double glu = cap_pf * glu_rate[i];
    const double ach = cap_pf * ach_rate[i];
    const double total = leak_ns + glu + ach;
    const double scaled = dt * total / cap_pf;
    const double phi = scaled == 0. ? 1. : -expm1(-scaled) / scaled;
    const double current = current_pa + leak_ns * (leak_mv - old)
                                        + glu * (glu_mv - old) + ach * (ach_mv - old);
    const double next = old + (dt / cap_pf) * phi * current;
    if (!isfinite(next) || !isfinite(total) || glu < 0. || ach < 0.) {
        atomicExch(failure, 1);
        return;
    }
    voltage[target] = next;
}
