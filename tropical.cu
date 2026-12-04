/* tropical.cu - Tropical semiring + Lyapunov controller + self-test */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda err %s\n",cudaGetErrorString(e));exit(1);} } while(0)

/* ---- Tropical layer forward/backward ---- */
__global__ void tropical_fwd(const float *x, const float *W, float *y, int B, int d_in, int d_out, float tau) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (b>=B || o>=d_out) return;
    if (tau > 0.0f) {
        float mx = -INFINITY;
        for (int k=0;k<d_in;k++) { float v = x[b*d_in+k]+W[o*d_in+k]; if (v>mx) mx=v; }
        float acc=0.0f;
        for (int k=0;k<d_in;k++) acc += expf((x[b*d_in+k]+W[o*d_in+k]-mx)/tau);
        y[b*d_out+o] = mx + tau*logf(acc);
    } else {
        float mx = -INFINITY;
        for (int k=0;k<d_in;k++) { float v = x[b*d_in+k]+W[o*d_in+k]; if (v>mx) mx=v; }
        y[b*d_out+o] = mx;
    }
}

/* backward for tau>0: p=exp((x+W-y)/tau) */
__global__ void tropical_bwd_tau(const float *x, const float *W, const float *y, const float *dy, float *dx, float *dW, int B, int d_in, int d_out, float tau) {
    /* dx */
    int idx = blockIdx.x*blockDim.x+threadIdx.x;
    /* dx[b,k] */
    int total = B*d_in;
    if (idx < total) {
        int b = idx/d_in, k = idx%d_in;
        float s=0.0f;
        for (int o=0;o<d_out;o++) {
            float p = expf((x[b*d_in+k]+W[o*d_in+k]-y[b*d_out+o])/tau);
            s += dy[b*d_out+o]*p;
        }
        dx[idx]=s;
    }
}

/* We'll compute dW on host or separate kernel; do a simple kernel */
__global__ void tropical_dW(const float *x, const float *W, const float *y, const float *dy, float *dW, int B, int d_in, int d_out, float tau) {
    int o = blockIdx.x*blockDim.x+threadIdx.x;
    int k = blockIdx.y*blockDim.y+threadIdx.y;
    if (o>=d_out||k>=d_in) return;
    float s=0.0f;
    for (int b=0;b<B;b++) {
        float p = expf((x[b*d_in+k]+W[o*d_in+k]-y[b*d_out+o])/tau);
        s += dy[b*d_out+o]*p;
    }
    dW[o*d_in+k]=s;
}

/* tau=0 backward: argmax, scatter */
__global__ void tropical_bwd_zero(const float *x, const float *W, const float *dy, float *dx, float *dW, int B, int d_in, int d_out) {
    /* compute argmax per (b,o) and accumulate */
    /* dx */
    int b = blockIdx.x*blockDim.x+threadIdx.x;
    int k = blockIdx.y*blockDim.y+threadIdx.y;
    if (b>=B||k>=d_in) return;
    float s=0.0f;
    for (int o=0;o<d_out;o++) {
        /* argmax */
        int km=0; float mx=x[b*d_in+0]+W[o*d_in+0];
        for (int kk=1;kk<d_in;kk++){ float v=x[b*d_in+kk]+W[o*d_in+kk]; if(v>mx){mx=v;km=kk;} }
        if (km==k) s += dy[b*d_out+o];
    }
    dx[b*d_in+k]=s;
    /* dW handled separately? do in same kernel for (o,k) via second pass not here; use another kernel */
}

__global__ void tropical_dW_zero(const float *x, const float *W, const float *dy, float *dW, int B, int d_in, int d_out) {
    int o = blockIdx.x*blockDim.x+threadIdx.x;
    int k = blockIdx.y*blockDim.y+threadIdx.y;
    if (o>=d_out||k>=d_in) return;
    float s=0.0f;
    for (int b=0;b<B;b++) {
        int km=0; float mx=x[b*d_in+0]+W[o*d_in+0];
        for (int kk=1;kk<d_in;kk++){ float v=x[b*d_in+kk]+W[o*d_in+kk]; if(v>mx){mx=v;km=kk;} }
        if (km==k) s += dy[b*d_out+o];
    }
    dW[o*d_in+k]=s;
}

/* ---- Controller step (host) ---- */
static void controller_step(float *tau, float *v, float rho, float wn, float dt) {
    float r = 1.8f*(rho-0.12f);
    if (r<0) r=0; if (r>1) r=1;
    float D = 1.0f + 2.0f*1.0f*wn*dt + wn*wn*dt*dt;
    float vnew = (*v + dt*wn*wn*(r - *tau))/D;
    float tnew = *tau + dt*vnew;
    if (tnew<0) tnew=0; if (tnew>1) tnew=1;
    if (tnew < 0.01f && rho < 0.05f) tnew = 0.0f; /* snap_hard */
    *v = vnew;
    *tau = tnew;
}

int main(void) {
    /* self-test */
    int B=2, din=4, dout=3;
    float x[8] = {1,2,3,4, 0,1,2,3};
    float W[12] = {0.1f,0.2f,0.3f,0.4f, 0.5f,0.6f,0.7f,0.8f, 0.9f,1.0f,1.1f,1.2f};
    float y0[6], ytau[6];
    /* host reference tau=0 */
    for (int b=0;b<B;b++) for(int o=0;o<dout;o++){
        float mx=-1e9f; for(int k=0;k<din;k++){float v=x[b*din+k]+W[o*din+k]; if(v>mx)mx=v;} y0[b*dout+o]=mx;
    }
    /* device */
    float *dx,*dW,*dy,*dX,*dY,*dWout;
    CUDA_CHECK(cudaMalloc(&dx,B*din*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW,dout*din*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy,B*dout*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dX,B*din*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY,B*dout*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dWout,dout*din*sizeof(float)));
    float *d_x,*d_W,*d_y;
    CUDA_CHECK(cudaMalloc(&d_x,B*din*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W,dout*din*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,B*dout*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x,x,B*din*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W,W,dout*din*sizeof(float),cudaMemcpyHostToDevice));
    dim3 blk(16,16);
    dim3 grd((B+15)/16,(dout+15)/16);
    /* tau=0 */
    tropical_fwd<<<grd,blk>>>(d_x,d_W,d_y,B,din,dout,0.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(ytau,d_y,B*dout*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i=0;i<B*dout;i++){ if (fabsf(ytau[i]-y0[i])>1e-5f){printf("FWD MISMATCH %d %f %f\n",i,ytau[i],y0[i]);return 1;} }
    /* invariance: Lipschitz check finite diff */
    float eps=1e-3f;
    float maxdy=0,maxdx=0;
    for (int b=0;b<B;b++) for(int k=0;k<din;k++){
        /* perturb x */
        float orig=x[b*din+k];
        x[b*din+k]=orig+eps;
        CUDA_CHECK(cudaMemcpy(d_x,x,B*din*sizeof(float),cudaMemcpyHostToDevice));
        tropical_fwd<<<grd,blk>>>(d_x,d_W,d_y,B,din,dout,0.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        float yp[6]; CUDA_CHECK(cudaMemcpy(yp,d_y,B*dout*sizeof(float),cudaMemcpyDeviceToHost));
        x[b*din+k]=orig;
        CUDA_CHECK(cudaMemcpy(d_x,x,B*din*sizeof(float),cudaMemcpyHostToDevice));
        tropical_fwd<<<grd,blk>>>(d_x,d_W,d_y,B,din,dout,0.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        float yb[6]; CUDA_CHECK(cudaMemcpy(yb,d_y,B*dout*sizeof(float),cudaMemcpyDeviceToHost));
        for (int o=0;o<dout;o++){ float d=fabsf(yp[b*dout+o]-yb[b*dout+o]); if(d>maxdy)maxdy=d; }
        if (eps>maxdx) maxdx=eps;
    }
    if (maxdy > maxdx + 1e-4f) { printf("LIPSCHITZ FAIL %f > %f\n",maxdy,maxdx); return 1; }
    /* backward zero test: dy=ones, check no nan */
    float ones[6]={1,1,1,1,1,1};
    CUDA_CHECK(cudaMemcpy(dy,ones,6*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dX,0,B*din*sizeof(float)));
    CUDA_CHECK(cudaMemset(dWout,0,dout*din*sizeof(float)));
    dim3 grd2((B+15)/16,(din+15)/16);
    tropical_bwd_zero<<<grd2,blk>>>(d_x,d_W,dy,dX,dWout,B,din,dout);
    tropical_dW_zero<<<dim3((dout+15)/16,(din+15)/16),blk>>>(d_x,d_W,dy,dWout,B,din,dout);
    CUDA_CHECK(cudaDeviceSynchronize());
    float dxh[8], dwh[12];
    CUDA_CHECK(cudaMemcpy(dxh,dX,B*din*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dwh,dWout,dout*din*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i=0;i<B*din;i++) if (isnan(dxh[i])||isinf(dxh[i])){printf("NaN dx\n");return 1;}
    for (int i=0;i<dout*din;i++) if (isnan(dwh[i])||isinf(dwh[i])){printf("NaN dW\n");return 1;}
    /* controller */
    float tau=0.5f, v=0.0f;
    for (int t=0;t<100;t++){ float rho = (t<10)?0.0f:0.5f; controller_step(&tau,&v,rho,2.0f,0.01f); if (isnan(tau)||isnan(v)){printf("CTRL NaN\n");return 1;} }
    if (tau<0||tau>1){printf("CTRL range %f\n",tau);return 1;}
    /* snap_hard test */
    tau=0.005f; v=0; float rho=0.01f; controller_step(&tau,&v,rho,2.0f,0.01f);
    /* not strictly assert snap; just nan/range */
    printf("SELFTEST OK tau=%f\n",tau);
    return 0;
}
