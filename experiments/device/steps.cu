// One sequence per decode. B=width, H=16, P=128. No fast-math or FTZ.
#define D (B/16)
#define V 50257
#define STEPS 24
extern "C" __global__ void begin(const int* ids,const int* state,const float* emb,const float* pos,float* x){
  int j=threadIdx.x; int t=state[0], idx=state[1]?state[2]:ids[t];
  x[j]=emb[idx*B+j]+pos[(128+t)*B+j];
}
__device__ __forceinline__ float sum32(float v){
#pragma unroll
  for(int j=16;j;j>>=1) v+=__shfl_xor_sync(0xffffffff,v,j);
  return v;
}
__device__ __forceinline__ float max32(float v){
#pragma unroll
  for(int j=16;j;j>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,j));
  return v;
}
__device__ __forceinline__ float whole(float a,float* temp){
  int j=threadIdx.x,l=j&31;
  float u=sum32(a);
  if(!l)temp[j/32]=u;
  __syncthreads();
  float z=sum32(l<B/32?temp[l]:0.f);
  __syncthreads();
  return z;
}
extern "C" __global__ void ln(const float* x,const float* w,const float* b,float* z){
  __shared__ float temp[B/32];
  int j=threadIdx.x;
  float a=x[j];
  float d=a-whole(a,temp)*(1.f/B);
  float m=whole(d*d,temp)*(1.f/B);
  z[j]=fmaf(d*rsqrtf(m+1.e-5f),w[j],b[j]);
}
template<int C,int R,int type>
__device__ __forceinline__ void mvcore(const float* a,const float* x,const float* bias,float* z,const int* state){
  int i=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x&31;
  if(i>=R)return;
  const float* p=a+i*C;
  float a0=0,a1=0,a2=0,a3=0;
#pragma unroll 4
  for(int j=l;j<C;j+=128){
    a0=fmaf(p[j],x[j],a0);
    a1=fmaf(p[j+32],x[j+32],a1);
    a2=fmaf(p[j+64],x[j+64],a2);
    a3=fmaf(p[j+96],x[j+96],a3);
  }
  float s=sum32((a0+a1)+(a2+a3));
  if(l==0){
    if(type==0) z[i]=s;
    if(type==1) z[i]+=s+bias[i];
    if(type==2) {
      float f=s+bias[i];
      z[i]=.5f*f*(1.f+tanhf(.7978845608f*(f+.044715f*f*f*f)));
    }
    if(type==3) z[state[0]*V+i]=s;
  }
}
extern "C" __global__ void qkv(const float* a,const float* x,float* z){mvcore<B,3*B,0>(a,x,0,z,0);}
extern "C" __global__ void proj(const float* a,const float* x,const float* b,float* z){mvcore<B,B,1>(a,x,b,z,0);}
extern "C" __global__ void fwd(const float* a,const float* x,const float* b,float* z){mvcore<B,4*B,2>(a,x,b,z,0);}
extern "C" __global__ void back(const float* a,const float* x,const float* b,float* z){mvcore<4*B,B,1>(a,x,b,z,0);}
extern "C" __global__ void vocab(const float* a,const float* x,float* z,const int* st){mvcore<B,V,3>(a,x,0,z,st);}
extern "C" __global__ void pick(const float* table,int* state){
  int j=threadIdx.x,t=state[0];
  const float* row=table+t*V;
  __shared__ int best[256];
  int m=j;
  for(int i=j+256;i<V;i+=256) if(row[i]>row[m])m=i;
  best[j]=m;
  __syncthreads();
  for(int s=128;s;s>>=1){
    if(j<s){
      int w=best[j+s],v=best[j];
      if(row[w]>row[v]||(row[w]==row[v]&&w<v))best[j]=w;
    }
    __syncthreads();
  }
  if(j==0){
    state[2]=best[0];
    int n=t+1;
    if(n==STEPS){n=0;state[2]=state[3];}
    state[0]=n;
  }
}
__device__ __forceinline__ float fp16(const void* a,int i){
  float w; unsigned short h=((const unsigned short*)a)[i];
  asm("cvt.f32.f16 %0,%1;" : "=f"(w):"h"(h));
  return w;
}
// K,V are [head,channel,token]. Live rows [layer,head,side,channel,token].
template<int KIND,bool GUARD>
__device__ __forceinline__ void rc(int layer,const int* st,const float* x,
 const float* fk,const float* fv,const void* ck,const void* cv,
 const unsigned int* hi,const float* meta,const float* r2,
 float* live,float* out,int* decisions){
  int h=blockIdx.x,t=threadIdx.x,step=st[0],warp=t/32,lane=t&31;
  __shared__ float block[5][D+1],ma[5];
  bool valid=t<=128+step;
  float norm=0.f;
  if(GUARD){
#pragma unroll
    for(int j=0;j<D;j++){float a=x[h*D+j]; norm=fmaf(a,a,norm);}
  }
  bool use=(!GUARD)||(norm<=r2[h]);
  if(!t) decisions[step*128+16*layer+h]=use?1:0;
  float s=0.f;
#pragma unroll
  for(int j=0;j<D;j++){
    int o=(D*h+j)*128+t;
    float b=0;
    if(t<128){
      if(!use||KIND==0)b=fk[o];
      else if(KIND==1)b=fp16(ck,o);
      else{
        float u=KIND==2?(float)((const unsigned char*)ck)[o]:(float)((const unsigned short*)ck)[o];
        b=fmaf(u,meta[4*h*D+D+j],meta[4*h*D+j]);
      }
    }else if(valid){
      int f=(2*h*D+j)*32+t-128;
      if(t==128+step)live[f]=x[B+h*D+j];
      b=live[f];
    }
    s=fmaf(x[h*D+j],b,s);
  }
  float y=max32(valid?s:-3.4028234e38f);
  if(!lane)ma[warp]=y;
  __syncthreads();
  float high=ma[0];
#pragma unroll
  for(int j=1;j<5;j++)high=fmaxf(high,ma[j]);
  float a=valid?expf(s-high):0;
  float w=sum32(a);
  if(!lane)block[warp][D]=w;
  unsigned int bits=0;
  if(KIND==3&&use&&t<128){
    if(D==16)bits=((const unsigned short*)hi)[h*128+t];else bits=hi[h*128+t];
  }
#pragma unroll
  for(int j=0;j<D;j++){
    int o=(D*h+j)*128+t;
    float b=0.f;
    if(t<128){
      if(!use||KIND==0)b=fv[o];
      else if(KIND==1)b=fp16(cv,o);
      else {
        unsigned int u=((const unsigned char*)cv)[o];
        if(KIND==3)u|=((bits>>j)&1)<<8;
        b=fmaf((float)u,meta[4*h*D+3*D+j],meta[4*h*D+2*D+j]);
      }
    }else if(valid){
      int f=(2*h*D+D+j)*32+t-128;
      if(t==128+step)live[f]=x[2*B+h*D+j];
      b=live[f];
    }
    float sum=sum32(a*b);
    if(!lane)block[warp][j]=sum;
  }
  __syncthreads();
  if(t<D){
    float num=0.f,den=0.f;
#pragma unroll
    for(int j=0;j<5;j++){num+=block[j][t];den+=block[j][D];}
    out[h*D+t]=num/den;
  }
}
#define READFN(id,kind,guard) extern "C" __global__ void id(int layer,const int* st,const float* x,const float* fk,const float* fv,const void* ck,const void* cv,const unsigned int* hi,const float* meta,const float* r2,float* live,float* out,int* decisions){rc<kind,guard>(layer,st,x,fk,fv,ck,cv,hi,meta,r2,live,out,decisions);}
READFN(orig,0,false)
READFN(halfraw,1,false)
READFN(byteraw,2,false)
READFN(halfcheck,1,true)
READFN(bytecheck,2,true)
READFN(packed,3,true)
