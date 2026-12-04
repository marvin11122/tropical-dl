#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t e = (call);                                                        \
        if (e != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA Error [%s:%d]: %s\n", __FILE__, __LINE__,            \
                    cudaGetErrorString(e));                                            \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

static uint32_t rng_state = 0x1337BEEFu;
static inline float rand_uniform(float lo, float hi) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    float u = (float)(x & 0x00FFFFFFu) / (float)0x01000000u;
    return lo + (hi - lo) * u;
}

struct SCtrlState { double tau; double vel; double wn; double zeta; };

static double s_ctrl_step(SCtrlState *st, double dead_ratio, double dt, bool force_zero, bool *snapped) {
    double ref = force_zero ? 0.0 : fmin(0.6, fmax(0.0, 0.9 * (dead_ratio - 0.50)));
    double wn = st->wn;
    double d = 1.0 + 2.0 * st->zeta * wn * dt + (wn * wn) * (dt * dt);
    double v_new = (st->vel + dt * (wn * wn) * (ref - st->tau)) / d;
    double t_new = fmin(1.0, fmax(0.0, st->tau + dt * v_new));
    st->vel = v_new;
    st->tau = t_new;
    if (force_zero && t_new < 0.01) { st->tau = 0.0; st->vel = 0.0; *snapped = true; }
    else if (!force_zero && t_new < 0.01 && dead_ratio < 0.85) { /* snap condition */ }
    double e = st->tau - ref;
    return 0.5 * (wn * wn) * (e * e) + 0.5 * (st->vel * st->vel);
}

__device__ __forceinline__ void warp_merge_lse(float &ma, float &la, float mb, float lb, float tau) {
    if (lb <= 0.0f) return;
    if (la <= 0.0f) { ma = mb; la = lb; return; }
    float mn = fmaxf(ma, mb);
    la = la * expf((ma - mn) / tau) + lb * expf((mb - mn) / tau);
    ma = mn;
}

__global__ void max_plus_fwd_kernel(const float *__restrict__ x,const float *__restrict__ W,float *__restrict__ y,int32_t *__restrict__ argmax_idx,int B,int IN,int OUT,float tau){
    int warp_id=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    int lane=threadIdx.x&31;
    if(warp_id>=B*OUT) return;
    int b=warp_id/OUT, o=warp_id%OUT;
    const float*xb=x+b*IN; const float*wo=W+o*IN;
    if(tau>0.0f){
        float m=-FLT_MAX,l=0.0f;
        for(int k=lane;k<IN;k+=32){
            float v=xb[k]+wo[k];
            if(l<=0.0f){m=v;l=1.0f;}
            else if(v>m){l=l*expf((m-v)/tau)+1.0f;m=v;}
            else{l+=expf((v-m)/tau);}
        }
        for(int off=16;off>0;off>>=1) warp_merge_lse(m,l,__shfl_down_sync(0xffffffffu,m,off),__shfl_down_sync(0xffffffffu,l,off),tau);
        if(lane==0) y[warp_id]=m+tau*logf(l);
    } else {
        float bv=-FLT_MAX; int32_t bk=0;
        for(int k=lane;k<IN;k+=32){float v=xb[k]+wo[k]; if(v>bv){bv=v;bk=k;}}
        for(int off=16;off>0;off>>=1){float vo=__shfl_down_sync(0xffffffffu,bv,off); int32_t ko=__shfl_down_sync(0xffffffffu,bk,off); if(vo>bv){bv=vo;bk=ko;}}
        if(lane==0){y[warp_id]=bv; if(argmax_idx) argmax_idx[warp_id]=bk;}
    }
}

__global__ void max_plus_bwd_kernel(const float *__restrict__ go,const float *__restrict__ x,const float *__restrict__ W,const float *__restrict__ y,const int32_t *__restrict__ argmax_idx,float *__restrict__ gx,float *__restrict__ gW,int B,int IN,int OUT,float tau){
    if(tau>0.0f){
        int warp_id=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
        int lane=threadIdx.x&31;
        if(warp_id>=B*OUT) return;
        int b=warp_id/OUT,o=warp_id%OUT;
        float g=go[warp_id],yo=y[warp_id];
        const float*xb=x+b*IN,*wo=W+o*IN;
        for(int k=lane;k<IN;k+=32){
            float p=expf(((xb[k]+wo[k])-yo)/tau);
            float c=g*p;
            if(gx) atomicAdd(gx+b*IN+k,c);
            atomicAdd(gW+o*IN+k,c);
        }
    } else {
        int idx=blockIdx.x*blockDim.x+threadIdx.x;
        if(idx>=B*OUT) return;
        int b=idx/OUT,o=idx%OUT;
        int32_t k=argmax_idx[idx];
        float g=go[idx];
        if(gx) atomicAdd(gx+b*IN+k,g);
        atomicAdd(gW+o*IN+k,g);
    }
}

__global__ void negate_kernel(const float*__restrict__ in,float*__restrict__ out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n) out[i]=-in[i];}

__global__ void diff_and_hinge_kernel(const float*__restrict__ yp,const float*__restrict__ yn,const float*__restrict__ target,float*__restrict__ yhat,float*__restrict__ gy_p,float*__restrict__ gy_n,float*__restrict__ loss_sum,int N){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    float pred=yp[i]-yn[i];
    float y=target[i];
    float margin=0.5f-y*pred;
    yhat[i]=pred;
    if(margin>0.0f){float g=-y/(float)N; gy_p[i]=g; gy_n[i]=-g; atomicAdd(loss_sum,margin/(float)N);}
    else{gy_p[i]=0.0f;gy_n[i]=0.0f;}
}

__global__ void add_negated_pair_kernel(const float*__restrict__ a,const float*__restrict__ b,float*__restrict__ out_neg,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n) out_neg[i]=-(a[i]+b[i]);}

__global__ void adam_step_kernel(float*__restrict__ w,const float*__restrict__ g,float*__restrict__ m,float*__restrict__ v,int n,float lr,float b1_corr,float b2_corr,int*__restrict__ dead_cnt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float gi=g[i];
    if(fabsf(gi)<1e-4f) atomicAdd(dead_cnt,1);
    float mi=0.9f*m[i]+0.1f*gi;
    float vi=0.999f*v[i]+0.001f*(gi*gi);
    m[i]=mi; v[i]=vi;
    float mh=mi/b1_corr; float vh=vi/b2_corr;
    w[i]-=lr*mh/(sqrtf(vh)+1e-8f);
}

static void launch_max_plus_fwd(const float*x,const float*W,float*y,int32_t*arg,int B,int IN,int OUT,float tau){
    int threads=256; int blocks=(B*OUT*32+threads-1)/threads;
    max_plus_fwd_kernel<<<blocks,threads>>>(x,W,y,arg,B,IN,OUT,tau);
}
static void launch_max_plus_bwd(const float*go,const float*x,const float*W,const float*y,const int32_t*arg,float*gx,float*gW,int B,int IN,int OUT,float tau){
    int threads=256;
    int blocks=(tau>0.0f)?((B*OUT*32+threads-1)/threads):((B*OUT+threads-1)/threads);
    max_plus_bwd_kernel<<<blocks,threads>>>(go,x,W,y,arg,gx,gW,B,IN,OUT,tau);
}

struct TensorAdam{float*w,*g,*m,*v;int n;};
static TensorAdam alloc_param(int n,float init_range){
    TensorAdam t; t.n=n;
    CUDA_CHECK(cudaMalloc(&t.w,n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t.g,n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t.m,n*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&t.v,n*sizeof(float)));
    CUDA_CHECK(cudaMemset(t.m,0,n*sizeof(float)));
    CUDA_CHECK(cudaMemset(t.v,0,n*sizeof(float)));
    float*h=(float*)malloc(n*sizeof(float));
    for(int i=0;i<n;i++) h[i]=rand_uniform(-init_range,init_range);
    CUDA_CHECK(cudaMemcpy(t.w,h,n*sizeof(float),cudaMemcpyHostToDevice));
    free(h); return t;
}
static void free_param(TensorAdam*t){cudaFree(t->w);cudaFree(t->g);cudaFree(t->m);cudaFree(t->v);}

int main(void){
    const int N=512,D_IN=5,H=32,OUT=1,STEPS=1200;
    float*h_X=(float*)malloc(N*D_IN*sizeof(float));
    float*h_Xneg=(float*)malloc(N*D_IN*sizeof(float));
    float*h_Y=(float*)malloc(N*sizeof(float));
    for(int i=0;i<N;i++){
        float x0=rand_uniform(-1.0f,1.0f); float x1=rand_uniform(-1.0f,1.0f);
        float row[5]={x0,x1,-x0,-x1,0.0f};
        for(int k=0;k<D_IN;k++){h_X[i*D_IN+k]=row[k]; h_Xneg[i*D_IN+k]=-row[k];}
        h_Y[i]=(x0*x1>0.0f)?1.0f:-1.0f;
    }
    float*d_Xneg,*d_Y,*d_zneg,*d_z,*d_yp,*d_yn,*d_yhat;
    float*d_gyp,*d_gyn,*d_gzp,*d_gzn,*d_gz_neg,*d_loss_sum;
    int32_t*d_arg1,*d_argp,*d_argn; int*d_dead_cnt;
    CUDA_CHECK(cudaMalloc(&d_Xneg,N*D_IN*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y,N*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Xneg,h_Xneg,N*D_IN*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y,h_Y,N*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_zneg,N*H*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z,N*H*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yp,N*OUT*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yn,N*OUT*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yhat,N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gyp,N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gyn,N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gzp,N*H*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gzn,N*H*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gz_neg,N*H*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loss_sum,sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dead_cnt,sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_arg1,N*H*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_argp,N*OUT*sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_argn,N*OUT*sizeof(int32_t)));
    TensorAdam W1=alloc_param(H*D_IN,2.0f);
    TensorAdam Up=alloc_param(OUT*H,2.0f);
    TensorAdam Un=alloc_param(OUT*H,2.0f);
    int total_params=W1.n+Up.n+Un.n;
    SCtrlState ctrl={.tau=0.6,.vel=0.0,.wn=0.9,.zeta=1.0};
    bool snapped=false;
    for(int step=1;step<=STEPS;step++){
        float tau=(float)ctrl.tau;
        CUDA_CHECK(cudaMemset(d_loss_sum,0,sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dead_cnt,0,sizeof(int)));
        CUDA_CHECK(cudaMemset(W1.g,0,W1.n*sizeof(float)));
        CUDA_CHECK(cudaMemset(Up.g,0,Up.n*sizeof(float)));
        CUDA_CHECK(cudaMemset(Un.g,0,Un.n*sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gzp,0,N*H*sizeof(float)));
        CUDA_CHECK(cudaMemset(d_gzn,0,N*H*sizeof(float)));
        launch_max_plus_fwd(d_Xneg,W1.w,d_zneg,d_arg1,N,D_IN,H,tau);
        negate_kernel<<<(N*H+255)/256,256>>>(d_zneg,d_z,N*H);
        launch_max_plus_fwd(d_z,Up.w,d_yp,d_argp,N,H,OUT,tau);
        launch_max_plus_fwd(d_z,Un.w,d_yn,d_argn,N,H,OUT,tau);
        diff_and_hinge_kernel<<<(N+255)/256,256>>>(d_yp,d_yn,d_Y,d_yhat,d_gyp,d_gyn,d_loss_sum,N);
        launch_max_plus_bwd(d_gyp,d_z,Up.w,d_yp,d_argp,d_gzp,Up.g,N,H,OUT,tau);
        launch_max_plus_bwd(d_gyn,d_z,Un.w,d_yn,d_argn,d_gzn,Un.g,N,H,OUT,tau);
        add_negated_pair_kernel<<<(N*H+255)/256,256>>>(d_gzp,d_gzn,d_gz_neg,N*H);
        launch_max_plus_bwd(d_gz_neg,d_Xneg,W1.w,d_zneg,d_arg1,NULL,W1.g,N,D_IN,H,tau);
        float b1c=1.0f-powf(0.9f,(float)step);
        float b2c=1.0f-powf(0.999f,(float)step);
        float lr=snapped?0.02f:0.06f;
        adam_step_kernel<<<(W1.n+255)/256,256>>>(W1.w,W1.g,W1.m,W1.v,W1.n,lr,b1c,b2c,d_dead_cnt);
        adam_step_kernel<<<(Up.n+255)/256,256>>>(Up.w,Up.g,Up.m,Up.v,Up.n,lr,b1c,b2c,d_dead_cnt);
        adam_step_kernel<<<(Un.n+255)/256,256>>>(Un.w,Un.g,Un.m,Un.v,Un.n,lr,b1c,b2c,d_dead_cnt);
        CUDA_CHECK(cudaDeviceSynchronize());
        float h_loss=0.0f; int h_dead=0;
        CUDA_CHECK(cudaMemcpy(&h_loss,d_loss_sum,sizeof(float),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_dead,d_dead_cnt,sizeof(int),cudaMemcpyDeviceToHost));
        double dead_ratio=(double)h_dead/(double)total_params;
        double lyap_v=s_ctrl_step(&ctrl,dead_ratio,0.05,step>=900,&snapped);
        if(step%150==0||step==STEPS) printf("step %4d | loss=%.4f | tau=%.4f | dead=%.2f%% | V=%.4f | snapped=%s\n",step,h_loss,ctrl.tau,dead_ratio*100.0,lyap_v,snapped?"HARD-0MUL":"SOFT");
    }
    launch_max_plus_fwd(d_Xneg,W1.w,d_zneg,d_arg1,N,D_IN,H,0.0f);
    negate_kernel<<<(N*H+255)/256,256>>>(d_zneg,d_z,N*H);
    launch_max_plus_fwd(d_z,Up.w,d_yp,d_argp,N,H,OUT,0.0f);
    launch_max_plus_fwd(d_z,Un.w,d_yn,d_argn,N,H,OUT,0.0f);
    diff_and_hinge_kernel<<<(N+255)/256,256>>>(d_yp,d_yn,d_Y,d_yhat,d_gyp,d_gyn,d_loss_sum,N);
    CUDA_CHECK(cudaDeviceSynchronize());
    float*h_pred=(float*)malloc(N*sizeof(float));
    float*h_pred_pert=(float*)malloc(N*sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_pred,d_yhat,N*sizeof(float),cudaMemcpyDeviceToHost));
    int correct=0;
    for(int i=0;i<N;i++) if((h_pred[i]>0.0f)==(h_Y[i]>0.0f)) correct++;
    const float eps=0.05f;
    for(int i=0;i<N*D_IN;i++) h_Xneg[i]-=((i%D_IN)<2?eps:((i%D_IN)<4?-eps:0.0f));
    CUDA_CHECK(cudaMemcpy(d_Xneg,h_Xneg,N*D_IN*sizeof(float),cudaMemcpyHostToDevice));
    launch_max_plus_fwd(d_Xneg,W1.w,d_zneg,d_arg1,N,D_IN,H,0.0f);
    negate_kernel<<<(N*H+255)/256,256>>>(d_zneg,d_z,N*H);
    launch_max_plus_fwd(d_z,Up.w,d_yp,d_argp,N,H,OUT,0.0f);
    launch_max_plus_fwd(d_z,Un.w,d_yn,d_argn,N,H,OUT,0.0f);
    diff_and_hinge_kernel<<<(N+255)/256,256>>>(d_yp,d_yn,d_Y,d_yhat,d_gyp,d_gyn,d_loss_sum,N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_pred_pert,d_yhat,N*sizeof(float),cudaMemcpyDeviceToHost));
    float max_delta=0.0f;
    for(int i=0;i<N;i++){float d=fabsf(h_pred_pert[i]-h_pred[i]); if(d>max_delta) max_delta=d;}
    printf("\n[HARD INFERENCE tau=0.0 (0 Multiplikationen)]\n");
    printf("  XOR Accuracy: %.2f%% (%d/%d)\n",100.0*correct/N,correct,N);
    printf("  Lipschitz Verify (eps=0.05, bound<=0.10): max |df| = %.6f (%s)\n",max_delta,(max_delta<=2.0f*eps+1e-5f)?"VERIFIED":"VIOLATED");
    FILE*wf=fopen("omni_weights.bin","wb");
    if(wf){
        float*buf=(float*)malloc(W1.n*sizeof(float));
        CUDA_CHECK(cudaMemcpy(buf,W1.w,W1.n*sizeof(float),cudaMemcpyDeviceToHost)); fwrite(buf,sizeof(float),W1.n,wf);
        CUDA_CHECK(cudaMemcpy(buf,Up.w,Up.n*sizeof(float),cudaMemcpyDeviceToHost)); fwrite(buf,sizeof(float),Up.n,wf);
        CUDA_CHECK(cudaMemcpy(buf,Un.w,Un.n*sizeof(float),cudaMemcpyDeviceToHost)); fwrite(buf,sizeof(float),Un.n,wf);
        free(buf); fclose(wf); printf("  Saved weights -> omni_weights.bin\n");
    }
    free(h_X);free(h_Xneg);free(h_Y);free(h_pred);free(h_pred_pert);
    free_param(&W1);free_param(&Up);free_param(&Un);
    cudaFree(d_Xneg);cudaFree(d_Y);cudaFree(d_zneg);cudaFree(d_z);
    cudaFree(d_yp);cudaFree(d_yn);cudaFree(d_yhat);
    cudaFree(d_gyp);cudaFree(d_gyn);cudaFree(d_gzp);cudaFree(d_gzn);
    cudaFree(d_gz_neg);cudaFree(d_loss_sum);cudaFree(d_dead_cnt);
    cudaFree(d_arg1);cudaFree(d_argp);cudaFree(d_argn);
    return 0;
}
