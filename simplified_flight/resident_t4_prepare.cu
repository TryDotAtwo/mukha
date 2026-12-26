using int64_t = long long;
using uint8_t = unsigned char;

__device__ double phi(double x) {
    return x == 0. ? 1. : -expm1(-x) / x;
}

extern "C" __global__ void prepare_t4(
    int64_t tick, int64_t n, int64_t slots, const int64_t* target, const int64_t* ready,
    const double* glu_rate, const double* ach_rate, double cap, double leak,
    double rest, double glu_rev, double ach_rev, double dt, double inv_tm,
    double inv_ts, double synapse_decay, double threshold, double* voltage, double* synapse,
    uint8_t* allowed, uint8_t* spikes, uint8_t* ring, int* failure
) {
    const int64_t cell = *target;
    const bool eligible = tick >= ready[cell];
    bool fired = false;
    if (eligible) {
        const double v = voltage[cell];
        const double glu = cap * *glu_rate;
        const double ach = cap * *ach_rate;
        const double k = (leak + glu + ach) / cap;
        const double receptor_current = leak * (rest - v) + glu * (glu_rev - v) + ach * (ach_rev - v);
        const double x = dt * fabs(k - inv_ts);
        const double point_delta = synapse[cell] * inv_tm * dt * exp(-fmin(k, inv_ts) * dt) * phi(x);
        const double next = v + dt / cap * phi(dt * k) * receptor_current + point_delta;
        if (!isfinite(next) || glu < 0. || ach < 0.) {
            *failure = 1;
        } else {
            voltage[cell] = next;
            synapse[cell] *= synapse_decay;
            fired = next > threshold;
        }
    }
    allowed[cell] = eligible;
    spikes[cell] = fired;
    ring[(tick % slots) * n + cell] = fired;
}
