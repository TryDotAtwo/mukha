using int64_t = long long;

extern "C" __global__ void ort_emit(
    int64_t count, const int64_t* source, double midpoint, double rise, double step,
    double* release, int64_t target_count, const int64_t* target, double* post_sample,
    int* failure, const double* voltage, double* emit, int clamp_pre, double clamped_pre
) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < target_count)
        post_sample[i] = voltage[target[i]];
    if (i >= count) return;
    const double pre = voltage[source[i]];
    if (!isfinite(pre)) {
        atomicExch(failure, 1);
        return;
    }
    const double release_voltage = clamp_pre ? clamped_pre : pre;
    const double equilibrium = .5 + .5 * tanh(.5 * (release_voltage - midpoint) / rise);
    const double next = release[i] + step * (equilibrium - release[i]);
    release[i] = next;
    emit[i] = next;
}

extern "C" __global__ void ort_deliver(
    int64_t count, const int64_t* target, const int64_t* row, const int64_t* source,
    const double* rate, const double* tonic, double dt, double chloride, double step,
    double* conductance, const double* post_sample, int* failure, const double* arrival, double* voltage,
    const unsigned char* allowed, int enabled
) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t post = target[i];
    const double old_v = post_sample[i];
    if (!isfinite(old_v)) {
        atomicExch(failure, 1);
        return;
    }
    double flow = 0.;
    for (int64_t e = row[i]; e < row[i + 1]; ++e)
        flow += rate[e] * arrival[source[e]];
    const double g = conductance[i] + step * (flow - conductance[i]);
    conductance[i] = g;
    if (enabled && allowed[post]) {
        const double kick = (chloride - old_v) * -expm1(-dt * g);
        const double next = voltage[post] + (kick - tonic[i]);
        if (!isfinite(next)) {
            atomicExch(failure, 1);
            return;
        }
        voltage[post] = next;
    }
}
