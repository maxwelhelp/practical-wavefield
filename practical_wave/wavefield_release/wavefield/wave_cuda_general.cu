// Independent initial conditions run in parallel. The Hamiltonian plan is shared.
#include <cuda_runtime.h>
#include <chrono>

constexpr int max_modes=64;
constexpr int max_weights=192;

template<class T>
__device__ void rotate(T *z,const T *config,int n,T sign) {
    for(int i=0;i<n;++i) {
        T q=z[i],p=z[i+n],c=config[i],s=sign*config[i+n];
        z[i]=c*q+s*p; z[i+n]=c*p-s*q;
    }
}

template<class T>
__device__ void propagate(T *z,T *d,T *g,const T *weights,
    const T *config,const int *plan,int n,int terms,T half_dt,bool reverse,T correction) {
    T dir=reverse?-1.f:1.f;
    rotate(z,config,n,dir);
    if(reverse) rotate(d,config,n,dir);
    for(int t=0;t<terms;++t) {
        const int *row=plan+5*t;
        int k=row[0], i=row[1],j=row[2],l=row[3];
        int ii=i<n?i+n:i-n,jj=j<n?j+n:j-n,ll=l<n?l+n:l-n;
        T h=row[4]*half_dt*dir, a=z[i],b=z[j],c=z[l],w=weights[k];
        T hi=(i<n?-h:h)*w, hj=(j<n?-h:h)*w, hl=(l<n?-h:h)*w;
        if(reverse) {
            T da=d[i],db=d[j],dc=d[l];
            g[k]-=correction*h*(da*b*c+a*db*c+a*b*dc);
            d[ii]+=hi*(db*c+b*dc); d[jj]+=hj*(da*c+a*dc); d[ll]+=hl*(da*b+a*db);
        }
        z[ii]+=hi*b*c; z[jj]+=hj*a*c; z[ll]+=hl*a*b;
    }
    rotate(z,config,n,dir);
    if(reverse) rotate(d,config,n,dir);
}

__global__ void run(const float *initial,const float *target,const float *param,const int *plan,
                    int n,int m,int count,int terms,int steps,float half_dt,float contraction,
                    unsigned long long observe,int seeded,float *output) {
    int sample=blockIdx.x*blockDim.x+threadIdx.x;
    if(sample>=count)return;
    float z[2*max_modes], d[2*max_modes],g[max_weights];
    for(int i=0;i<2*n;++i) z[i]=initial[sample*2*n+i];
    for(int s=0;s<steps;++s) {
        propagate(z,d,g,param,param+m,plan,n,terms,half_dt,false,1.f);
        for(int i=0;i<2*n;++i) z[i]*=contraction;
    }
    if(!observe) {
        for(int i=0;i<2*n;++i) output[sample*2*n+i]=z[i];
        return;
    }
    for(int i=0;i<m;++i)g[i]=0.f;
    for(int i=0;i<n;++i) {
        bool measured=(observe>>i)&1ULL;
        const float *error=target+sample*2*n;
        float dq=seeded?error[i]:2.f*(z[i]-error[i]);
        float dp=seeded?error[i+n]:2.f*(z[i+n]-error[i+n]);
        d[i]=measured?-dp:0.f;
        d[i+n]=measured?dq:0.f;
    }
    float expand=1.f/contraction, scale=contraction*contraction, correction=1.f;
    for(int s=0;s<steps;++s) {
        correction*=scale;
        for(int i=0;i<2*n;++i) { z[i]*=expand;d[i]*=expand; }
        propagate(z,d,g,param,param+m,plan,n,terms,half_dt,true,correction);
    }
    for(int i=0;i<m;++i)output[sample*m+i]=g[i];
}

struct Buffers {
    float *data=nullptr;
    int *plan=nullptr;
    size_t count=0, ops=0;
    ~Buffers(){cudaFree(data);cudaFree(plan);}
};

extern "C" Buffers *wave_create(){return new Buffers;}
extern "C" void wave_destroy(Buffers *p){delete p;}
extern "C" const char *wave_error(int code){return cudaGetErrorString(static_cast<cudaError_t>(code));}
extern "C" int wave_run(Buffers *memory,const float *initial,const float *target,const float *param,
 const int *plan,int n,int m,int count,int terms,int steps,float half_dt,float contraction,
 unsigned long long observe,int seeded,float *out,double *timing) {
    using clock=std::chrono::steady_clock;
    auto start=clock::now();
    auto seconds=[](auto a,auto b){return std::chrono::duration<double>(b-a).count();};
    size_t states=size_t(count)*(2*n), results=observe?size_t(count)*m:states;
    size_t config=m+2*n, need=states+(observe?states:0)+config+results;
    if(n>max_modes||m>max_weights||n<=0||m<=0||count<=0||terms<=0)return cudaErrorInvalidValue;
    cudaError_t err;
    if(memory->count<need) {
        cudaFree(memory->data); memory->data=nullptr;memory->count=0;
        if((err=cudaMalloc(&memory->data,need*sizeof(float)))!=cudaSuccess)return err;
        memory->count=need;
    }
    if(memory->ops<size_t(terms)) {
        cudaFree(memory->plan);memory->plan=nullptr;memory->ops=0;
        if((err=cudaMalloc(&memory->plan,size_t(terms)*5*sizeof(int)))!=cudaSuccess)return err;
        memory->ops=terms;
    }
    float *input=memory->data,*goal=input+states,*setting=goal+(observe?states:0),*result=setting+config;
    if((err=cudaMemcpy(input,initial,states*sizeof(float),cudaMemcpyHostToDevice))!=cudaSuccess)return err;
    if(observe&&(err=cudaMemcpy(goal,target,states*sizeof(float),cudaMemcpyHostToDevice))!=cudaSuccess)return err;
    if((err=cudaMemcpy(setting,param,config*sizeof(float),cudaMemcpyHostToDevice))!=cudaSuccess)return err;
    if((err=cudaMemcpy(memory->plan,plan,size_t(terms)*5*sizeof(int),cudaMemcpyHostToDevice))!=cudaSuccess)return err;
    auto ready=clock::now();
    run<<<(count+127)/128,128>>>(input,goal,setting,memory->plan,n,m,count,terms,steps,half_dt,contraction,observe,seeded,result);
    if((err=cudaDeviceSynchronize())!=cudaSuccess)return err;
    auto computed=clock::now();
    if((err=cudaMemcpy(out,result,results*sizeof(float),cudaMemcpyDeviceToHost))!=cudaSuccess)return err;
    timing[0]=seconds(start,ready)+seconds(computed,clock::now());
    timing[1]=seconds(ready,computed);
    return cudaSuccess;
}

// A known additive drive can be inverted by subtraction after each inverse step.
// Input storage is external. Neither the forward pass nor the echo uses a state tape.
template<class T>
__global__ void driven_echo(const T *initial, const T *drive, const T *target,
        const T *params, const int *plan, int n, int m, int terms,
        int steps, int count, int channels, T half_dt, T *final, T *reconstructed, T *gradient,
        int stride, T *anchors, T *worst) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= count) return;
    T z[2*max_modes], d[2*max_modes], g[max_weights];
    const int blocks = stride ? (steps-1)/stride+1 : 0;
    T *saved = stride ? anchors + sample*blocks*2*n : nullptr;
    for (int j=0; j<2*n; ++j) {
        z[j] = initial[sample*2*n+j];
        if (stride) saved[j] = z[j];
    }
    for (int tick=0; tick<steps; ++tick) {
        for (int j=0;j<channels;++j) z[j] += drive[(sample*steps+tick)*channels+j];
        propagate(z,d,g,params,params+m,plan,n,terms,half_dt,false,T(1));
        if (stride && tick+1<steps && (tick+1)%stride==0)
            for (int j=0; j<2*n; ++j) saved[((tick+1)/stride)*2*n+j] = z[j];
    }
    for (int j=0; j<2*n; ++j) final[sample*2*n+j] = z[j];
    if (!gradient) return;
    for (int j=0; j<m; ++j) g[j]=0;
    for (int j=0; j<n; ++j) {
        d[j] = -2*(z[n+j] - target[sample*2*n+n+j]);
        d[n+j] = 2*(z[j] - target[sample*2*n+j]);
    }
    T max_error = 0;
    for (int tick=steps-1; tick>=0; --tick) {
        propagate(z,d,g,params,params+m,plan,n,terms,half_dt,true,T(1));
        for (int j=0;j<channels;++j) z[j] -= drive[(sample*steps+tick)*channels+j];
        if (stride && tick%stride==0) {
            T error = 0, norm = 0;
            for (int j=0; j<2*n; ++j) {
                const T anchor = saved[(tick/stride)*2*n+j];
                const T delta = anchor-z[j];
                error += delta*delta;
                norm += anchor*anchor;
                if (tick) z[j] = anchor;
            }
            max_error = fmax(max_error, sqrt(error/fmax(norm,T(1e-22))));
        }
    }
    for (int j=0; j<2*n; ++j) reconstructed[sample*2*n+j] = z[j];
    for (int j=0; j<m; ++j) gradient[sample*m+j] = g[j];
    worst[sample] = max_error;
}

extern "C" int wave_driven_echo(const void *initial, const void *drive, const void *target,
        const void *params, const int *plan, int n, int m, int terms, int steps,
        int count, int channels, double half_dt, int fp64, void *final, void *reconstructed,
        void *gradient, int stride, void *anchors, void *worst, cudaStream_t stream) {
    if(n<=0 || n>max_modes || m<=0 || m>max_weights || terms<=0 || steps<=0 || count<=0 || channels<=0 || channels>n)
        return cudaErrorInvalidValue;
    dim3 threads(32), blocks((count+31)/32);
    if (fp64) {
        driven_echo<double><<<blocks,threads,0,stream>>>(
            static_cast<const double*>(initial), static_cast<const double*>(drive),
            static_cast<const double*>(target), static_cast<const double*>(params), plan,
            n,m,terms,steps,count,channels,half_dt,static_cast<double*>(final),
            static_cast<double*>(reconstructed),static_cast<double*>(gradient),stride,
            static_cast<double*>(anchors),static_cast<double*>(worst));
    } else {
        driven_echo<float><<<blocks,threads,0,stream>>>(
            static_cast<const float*>(initial), static_cast<const float*>(drive),
            static_cast<const float*>(target), static_cast<const float*>(params), plan,
            n,m,terms,steps,count,channels,static_cast<float>(half_dt),static_cast<float*>(final),
            static_cast<float*>(reconstructed),static_cast<float*>(gradient),stride,
            static_cast<float*>(anchors),static_cast<float*>(worst));
    }
    return cudaGetLastError();
}

extern "C" int wave_driven_local_bytes(int fp64) {
    cudaFuncAttributes attrs;
    cudaError_t status = fp64
        ? cudaFuncGetAttributes(&attrs, driven_echo<double>)
        : cudaFuncGetAttributes(&attrs, driven_echo<float>);
    return status == cudaSuccess ? static_cast<int>(attrs.localSizeBytes) : -static_cast<int>(status);
}
