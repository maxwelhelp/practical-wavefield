// Batched symplectic echo. Each thread advances one independent probe in FP32.
#include <cuda_runtime.h>

constexpr int modes = 7;
constexpr int weights = 4;
constexpr int state_size = 2 * modes;
constexpr int terms = 4 * weights;

__device__ __constant__ int triples[12] = {0,1,3, 3,2,4, 4,1,5, 5,2,6};
__device__ __constant__ int quadrature[12] = {0,0,0, 1,1,0, 0,1,1, 1,0,1};

__device__ void rotated(float* x, const float* c, const float* s, float direction) {
    for (int i = 0; i < modes; ++i) {
        float q = x[i], p = x[i+modes], signed_sine = direction * s[i];
        x[i] = c[i]*q + signed_sine*p;
        x[i+modes] = c[i]*p - signed_sine*q;
    }
}

template <bool reverse>
__device__ void segment(float* a, float* d, float* gradient, const float* g,
                        const float* cosines, const float* sines, float dt, float echo_scale) {
    constexpr float direction = reverse ? -1.0f : 1.0f;
    rotated(a, cosines, sines, direction);
    if (reverse) rotated(d, cosines, sines, direction);

    for (int i=0; i<2*terms; ++i) {
        const int op = i < terms ? i : 2*terms-i-1;
        const int edge = op / 4, term = op % 4;
        float h = (term == 1 ? -1.f : 1.f) * direction * dt * .5f;
        int pole[3], other[3];
        float x[3], delta[3];
        #pragma unroll
        for (int k=0; k<3; ++k) {
            const int mode = triples[edge*3+k], part = quadrature[term*3+k];
            pole[k] = mode + part*modes;
            other[k] = mode + (1-part)*modes;
            x[k] = a[pole[k]];
            if (reverse) delta[k] = d[pole[k]];
        }
        if (reverse) {
            gradient[edge] -= echo_scale*h*(delta[0]*x[1]*x[2] + x[0]*delta[1]*x[2] + x[0]*x[1]*delta[2]);
        }
        #pragma unroll
        for (int k=0; k<3; ++k) {
            const int j=(k+1)%3, l=(k+2)%3;
            const float factor=(pole[k]>=modes ? h : -h)*g[edge];
            a[other[k]] += factor*x[j]*x[l];
            if (reverse) d[other[k]] += factor*(delta[j]*x[l]+x[j]*delta[l]);
        }
    }
    rotated(a, cosines, sines, direction);
    if (reverse) rotated(d, cosines, sines, direction);
}

__global__ void echo_batch(const float* initial, const float* target, const float* fixed,
                           int count, int steps, float dt, float contract, int observed, float* gradients, float* codes) {
    const int sample=blockIdx.x*blockDim.x+threadIdx.x;
    if (sample>=count) return;
    float a[state_size], d[state_size]={}, result[weights]={};
    const float* cosines=fixed+weights, *sines=cosines+modes;
    for (int k=0; k<state_size; ++k) a[k]=initial[sample*state_size+k];
    for (int t=0; t<steps; ++t) {
        segment<false>(a,d,result,fixed,cosines,sines,dt,1.f);
        for (float& x : a) x *= contract;
    }
    for (int output=0; output<modes; ++output) {
        if (!(observed & (1 << output))) continue;
        d[output]=-2.f*(a[output+modes]-target[sample*state_size+output+modes]);
        d[output+modes]=2.f*(a[output]-target[sample*state_size+output]);
    }
    const float expand=1.f/contract;
    const float retain=contract*contract;
    float correction=1.f;
    for (int t=0; t<steps; ++t) {
        correction *= retain;
        for (int k=0; k<state_size; ++k) { a[k] *= expand; d[k] *= expand; }
        segment<true>(a,d,result,fixed,cosines,sines,dt,correction);
    }
    for (int k=0; k<weights; ++k) gradients[sample*weights+k]=result[k];
    for (int k=0; k<modes; ++k) {
        codes[sample*state_size+k]=d[k+modes]*correction;
        codes[sample*state_size+k+modes]=-d[k]*correction;
    }
}

// C ABI for the Python runner. Inputs/outputs are contiguous host buffers.
extern "C" int wave_echo(const float* initial, const float* target, const float* fixed,
                          int count, int steps, float dt, float contract, int observed,
                          float* gradients, float* codes) {
    float *device = nullptr;
    const size_t states=size_t(count)*state_size;
    const size_t params=size_t(count)*weights;
    const int config=weights+2*modes;
    cudaError_t status=cudaMalloc(&device,(3*states+params+config)*sizeof(float));
    if (status!=cudaSuccess) return status;
    float *goal=device+states, *setting=goal+states, *out=setting+config, *code=out+params;
    if ((status=cudaMemcpy(device,initial,states*sizeof(float),cudaMemcpyHostToDevice))==cudaSuccess &&
        (status=cudaMemcpy(goal,target,states*sizeof(float),cudaMemcpyHostToDevice))==cudaSuccess &&
        (status=cudaMemcpy(setting,fixed,config*sizeof(float),cudaMemcpyHostToDevice))==cudaSuccess) {
        echo_batch<<<(count+127)/128,128>>>(device,goal,setting,count,steps,dt,contract,observed,out,code);
        status=cudaGetLastError();
        if (status==cudaSuccess) status=cudaMemcpy(gradients,out,params*sizeof(float),cudaMemcpyDeviceToHost);
        if (status==cudaSuccess) status=cudaMemcpy(codes,code,states*sizeof(float),cudaMemcpyDeviceToHost);
    }
    cudaFree(device);
    return status;
}

extern "C" const char* wave_cuda_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
