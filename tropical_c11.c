#include <stdio.h>
#include <math.h>
#include <stdlib.h>

static void tropical_fwd(const float*x,const float*W,float*y,int B,int din,int dout,float tau){
  for(int b=0;b<B;b++)for(int o=0;o<dout;o++){
    if(tau>0){float mx=-1e30f;for(int k=0;k<din;k++){float v=x[b*din+k]+W[o*din+k];if(v>mx)mx=v;}float acc=0;for(int k=0;k<din;k++)acc+=expf((x[b*din+k]+W[o*din+k]-mx)/tau);y[b*dout+o]=mx+tau*logf(acc);}
    else{float mx=-1e30f;for(int k=0;k<din;k++){float v=x[b*din+k]+W[o*din+k];if(v>mx)mx=v;}y[b*dout+o]=mx;}
  }
}
int main(void){
  int B=2,din=4,dout=3;
  float x[8]={1,2,3,4,0,1,2,3};
  float W[12]={.1f,.2f,.3f,.4f,.5f,.6f,.7f,.8f,.9f,1.f,1.1f,1.2f};
  float y[6]; tropical_fwd(x,W,y,B,din,dout,0.0f);
  for(int i=0;i<6;i++) if(!isfinite(y[i])){printf("FAIL\n");return 1;}
  printf("C11 OK\n"); return 0;
}
