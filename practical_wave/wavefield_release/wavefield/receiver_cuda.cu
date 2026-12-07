// One delay port per CUDA block, one thread per spectral bin.
#include <cuda_runtime.h>

constexpr int bins = 64;

__global__ void detect(const float2* spectrum, const float* bands,
                       const float2* steering, const float* offset,
                       float threshold, float strength, int mode, float* scores) {
    __shared__ float a[bins], b[bins], left[bins], right[bins], real[bins], imag[bins];
    const int clip = blockIdx.x, port = blockIdx.y, k = threadIdx.x;
    const float2 x = spectrum[clip * 2 * bins + k];
    const float2 y = spectrum[(clip * 2 + 1) * bins + k];
    const float xpower = x.x * x.x + x.y * x.y;
    const float ypower = y.x * y.x + y.y * y.y;
    float gate = 1.0f;
    if (strength > 0.0f) {
        a[k] = left[k] = xpower;
        b[k] = right[k] = ypower;
        __syncthreads();
        for (int step = bins / 2; step > 0; step /= 2) {
            if (k < step) {
                left[k] += left[k + step];
                right[k] += right[k + step];
            }
            __syncthreads();
        }
        const float ratio = (left[0] / bins + .06f) / (right[0] / bins + .06f);
        float near_a = 0.0f, near_b = 0.0f;
        for (int neighbor = -2; neighbor <= 2; ++neighbor) {
            const int index = (k + neighbor + bins) & (bins - 1);
            near_a += a[index];
            near_b += b[index];
        }
        const float excess = fmaxf((near_b + .30f) / (near_a + .30f) * ratio - threshold, 0.f);
        gate = 1.0f / (1.0f + strength * excess);
        __syncthreads();  // All threads have read the wideband normalization.
    }
    const int frequency = port * bins + k;
    const float weight = bands[frequency] * gate;
    const float2 reference = steering[frequency];
    float r = (x.x * y.x + x.y * y.y) * gate;
    float i = (x.x * y.y - x.y * y.x) * gate;
    if (mode == 2) {
        const float whiten = 1.0f / fmaxf(sqrtf(r * r + i * i), 1e-6f);
        r *= whiten;
        i *= whiten;
    }
    left[k] = xpower * weight;
    right[k] = ypower * weight;
    real[k] = r * reference.x - i * reference.y;
    imag[k] = r * reference.y + i * reference.x;
    __syncthreads();
    for (int step = bins / 2; step > 0; step /= 2) {
        if (k < step) {
            if (mode == 0) {
                left[k] += left[k + step];
                right[k] += right[k + step];
            }
            real[k] += real[k + step];
            imag[k] += imag[k + step];
        }
        __syncthreads();
    }
    if (k == 0) {
        const float norm = (left[0] * right[0] + 1e-8f);
        const float cross = sqrtf(real[0] * real[0] + imag[0] * imag[0]);
        scores[clip * gridDim.y + port] = mode == 0 ? 18.0f * cross * rsqrtf(norm) + offset[port] : cross;
    }
}

extern "C" int phase_detect(const float2* data, const float* bands,
                            const float2* steering, const float* offset,
                            int batch, int ports, float threshold, float strength, int mode,
                            float* scores, cudaStream_t stream) {
    detect<<<dim3(batch, ports), bins, 0, stream>>>(
        data, bands, steering, offset, threshold, strength, mode, scores);
    return cudaGetLastError();
}
