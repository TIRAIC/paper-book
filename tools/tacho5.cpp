// tacho5 - predicts each letter and stores only the surprise. Lossless.
// 20 contexts, 3 repeat finders and a tiny pretrained LSTM (network.bin) are blended by a small mixer.
// Before any book it reads a built-in English sample (english.bin), so it starts out knowing English.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <emmintrin.h>
typedef uint8_t U8; typedef uint16_t U16; typedef uint32_t U32; typedef uint64_t U64;

// ---------- probability maths. Tables are rounded so every machine gets identical values ----------
static float ST[4096]; static float SQ[4096];           // stretch(p), squash(x) for x in [-12,12)
static void initTables(){
  for(int i=0;i<4096;i++){ double p=(i+0.5)/4096; ST[i]=(float)(floor(log(p/(1-p))*4096+0.5)/4096);
    double x=(i-2048)/170.0; SQ[i]=(float)(floor(65536.0*64/(1+exp(-x))+0.5)/(65536.0*64)); }
}
static inline float stretch16(int p){ return ST[p>>4]; }
static inline float squash(float x){ if(x>11.9f)x=11.9f; if(x<-11.9f)x=-11.9f; float f=x*170.0f+2048.0f; int i=(int)f; float w=f-i; return SQ[i]+(SQ[i+1]-SQ[i])*w; }

// ---------- mixer ----------
struct Mixer{
  int n,sets; std::vector<float> w; float lr; int sel; float pr; float* x;
  void init(int n_,int sets_,float lr_,float w0){ n=(n_+3)&~3; sets=sets_; lr=lr_; w.assign((size_t)n*sets+4,w0); sel=0; }
  float* W(){ return &w[(size_t)sel*n]; }
  float dot(float* in,int s){ x=in; sel=s; float* a=W(); __m128 t=_mm_setzero_ps(); for(int i=0;i<n;i+=4) t=_mm_add_ps(t,_mm_mul_ps(_mm_loadu_ps(a+i),_mm_loadu_ps(in+i)));
    float f[4]; _mm_storeu_ps(f,t); float d=(f[0]+f[1])+(f[2]+f[3]); if(d>11.5f)d=11.5f; if(d<-11.5f)d=-11.5f; pr=squash(d); return d; }
  void update(int y,float rate){ float e=(y-pr)*lr*rate; __m128 E=_mm_set1_ps(e); float* a=W(); for(int i=0;i<n;i+=4) _mm_storeu_ps(a+i,_mm_add_ps(_mm_loadu_ps(a+i),_mm_mul_ps(E,_mm_loadu_ps(x+i)))); }
};

// ---------- adaptive probability refinement ----------
struct APM{ std::vector<U16> t; int idx; void init(int n){ t.resize(n*33); for(int i=0;i<n;i++)for(int j=0;j<33;j++) t[i*33+j]=(U16)(squash((j-16)*0.5f)*65535); }
  float pp(float st,int cx){ float f=(st+8)*2; if(f<0)f=0; if(f>31.99f)f=31.99f; int j=(int)f; float w=f-j; idx=cx*33+j+(w>0.5f); return (t[cx*33+j]*(1-w)+t[cx*33+j+1]*w)/65536.0f; }
  void update(int y,int r){ int g=(y<<16)+(y<<r)-y-y; t[idx]+=(g-t[idx])>>r; } };

// ---------- context slots ----------
struct Slot{ U16 chk; U16 p; U8 n; U8 n0,n1; U8 last; };   // 8 bytes
static int TB=18; // slots per dial = 2^TB
static int REC[256]; static float RL=250,FINLR=0.0005f,D0=3,APW=1,LRS=0.7f; static int ML=1000;
#define NC 28
static const int DMASK=544768,DROP=-1,ADD=193,SELN=0; // only contexts that earned their place are on
 static float W0=0.10f;
struct Dial{
  std::vector<Slot> t; U32 mask; Slot* s; U32 sm; std::vector<U32> map; int mi;
  void init(){ Slot z; memset(&z,0,sizeof z); z.p=32768; t.assign((size_t)1<<TB,z); mask=(1u<<TB)-1; map.resize(16*16*4*2); for(int a=0;a<16;a++)for(int b=0;b<16;b++)for(int l=0;l<8;l++){ double p=(b+0.4)/(a+b+0.8); map[((a*16+b)*8+l)]=((U32)(p*4194303)<<10); } s=0; }
  Slot* find(U32 h){ U16 c=(U16)(h>>16); U32 i=(h*0x9E3779B1u)>>(32-TB); Slot* b=0; int low=999;
    for(int k=0;k<4;k++){ Slot* q=&t[(i^k)&mask]; if(q->chk==c && q->n) return q; if(q->n<low){ low=q->n; b=q; } }
    b->chk=c; b->p=32768; b->n=0; b->n0=b->n1=0; b->last=0; return b; }
};
static const int QN[41]={0,1,2,3,4,5,6,7,7,8,8,8,9,9,9,9,10,10,10,10,10,10,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,13,13,14};


// ---------- a tiny LSTM that learns while reading (no pretrained weights) ----------
static inline float fexp(float x){ if(x<-30)x=-30; if(x>30)x=30; float z=x*1.44269504f; int k=(int)(z+(z<0?-0.5f:0.5f)); float r=(z-k)*0.69314718f; float p=1+r*(1+r*(0.5f+r*(0.16666667f+r*(0.041666667f+r*0.0083333333f)))); union{ U32 i; float f; } u; u.i=(U32)(k+127)<<23; return p*u.f; }
static inline float fsig(float x){ return 1/(1+fexp(-x)); }
static inline float fdot(const float*a,const float*b,int n){ __m128 t=_mm_setzero_ps(),u=t; int i=0; for(;i+8<=n;i+=8){ t=_mm_add_ps(t,_mm_mul_ps(_mm_loadu_ps(a+i),_mm_loadu_ps(b+i))); u=_mm_add_ps(u,_mm_mul_ps(_mm_loadu_ps(a+i+4),_mm_loadu_ps(b+i+4))); } t=_mm_add_ps(t,u); float f[4]; _mm_storeu_ps(f,t); float r=(f[0]+f[1])+(f[2]+f[3]); for(;i<n;i++) r+=a[i]*b[i]; return r; }
static inline void faxpy(float*a,float k,const float*b,int n){ __m128 K=_mm_set1_ps(k); int i=0; for(;i+4<=n;i+=4) _mm_storeu_ps(a+i,_mm_add_ps(_mm_loadu_ps(a+i),_mm_mul_ps(K,_mm_loadu_ps(b+i)))); for(;i<n;i++) a[i]+=k*b[i]; }
struct Par{ std::vector<float> w,g,m,v; void init(int n,float r,U32&sd){ w.resize(n); g.assign(n,0); m.assign(n,0); v.assign(n,0); for(auto&x:w){ sd=sd*1664525u+1013904223u; x=((sd>>8)/16777216.0f*2-1)*r; } }
  void step(float lr,float c1,float c2){ int n=(int)w.size(); __m128 B1=_mm_set1_ps(0.9f),A1=_mm_set1_ps(0.1f),B2=_mm_set1_ps(0.999f),A2=_mm_set1_ps(0.001f),L=_mm_set1_ps(lr*c1),E=_mm_set1_ps(1e-6f),C2=_mm_set1_ps(c2),Z=_mm_setzero_ps(); int i=0; for(;i+4<=n;i+=4){ __m128 G=_mm_loadu_ps(&g[i]); __m128 M=_mm_add_ps(_mm_mul_ps(B1,_mm_loadu_ps(&m[i])),_mm_mul_ps(A1,G)); __m128 V=_mm_add_ps(_mm_mul_ps(B2,_mm_loadu_ps(&v[i])),_mm_mul_ps(A2,_mm_mul_ps(G,G))); _mm_storeu_ps(&m[i],M); _mm_storeu_ps(&v[i],V); _mm_storeu_ps(&w[i],_mm_sub_ps(_mm_loadu_ps(&w[i]),_mm_div_ps(_mm_mul_ps(L,M),_mm_add_ps(_mm_sqrt_ps(_mm_mul_ps(V,C2)),E)))); _mm_storeu_ps(&g[i],Z); } } };
static int NETC=192,NETH=16,NETL=2; static float NETLR=0.0003f,NETDEC=100000;
struct Net{
  int C,H,L,X,V; Par E[3][3],R[3][3],B[3][3],O,OB; // gates f,g,o : letter table, recurrent, bias
  std::vector<float> h,c,gf,gg,go,gx,pr; std::vector<int> sy,ty; int t; U64 steps; double b1,b2; float prob[256];
  float* at(std::vector<float>&v,int tt,int l){ return &v[((size_t)tt*L+l)*C]; }
  void init(){ C=NETC;H=NETH;L=NETL;X=2*C;V=256; U32 sd=12345; for(int l=0;l<L;l++)for(int k=0;k<3;k++){ E[l][k].init(V*C,0.1f,sd); R[l][k].init(C*X,(float)(1.0/sqrt((double)X)),sd); B[l][k].init(C,0,sd); if(k==0) for(auto&x:B[l][k].w) x=1.0f; }
    O.init(V*C*L,0.05f,sd); OB.init(V,0,sd); h.assign((H+1)*L*C,0);c=h;gf=h;gg=h;go=h; gx.assign((size_t)(H+1)*L*X,0); pr.assign((H+1)*V,0); sy.assign(H+1,0); ty.assign(H+1,0); t=0; steps=0;b1=b2=1; for(int i=0;i<256;i++) prob[i]=1/256.f; }
  bool load(const char*fn){ FILE*f=fopen(fn,"rb"); if(!f) return false; int hd[2]; if(fread(hd,4,2,f)!=2||hd[0]!=C||hd[1]!=L){ fclose(f); return false; } bool ok=true; std::vector<signed char> q; auto rd8=[&](Par&p){ float sc; q.resize(p.w.size()); if(fread(&sc,4,1,f)!=1||fread(q.data(),1,q.size(),f)!=q.size()) ok=false; else for(size_t i=0;i<q.size();i++) p.w[i]=q[i]*sc; };
    for(int l=0;l<L;l++)for(int k=0;k<3;k++){ rd8(E[l][k]); rd8(R[l][k]); rd8(B[l][k]); } rd8(O); rd8(OB); fclose(f); return ok; }
  bool frozen=false;
  // slot 0 holds the carried state; steps live in 1..H
  void forward(int s){ t++; sy[t]=s; for(int l=0;l<L;l++){ float* x=&gx[((size_t)t*L+l)*X]; memcpy(x,at(h,t-1,l),C*4); if(l) memcpy(x+C,at(h,t,l-1),C*4); else memset(x+C,0,C*4); int xn=l?X:C;
      float*F=at(gf,t,l),*G=at(gg,t,l),*Q=at(go,t,l),*cc=at(c,t,l),*pc=at(c,t-1,l),*hh=at(h,t,l);
      for(int i=0;i<C;i++){ float a=E[l][0].w[s*C+i]+B[l][0].w[i]+fdot(&R[l][0].w[i*X],x,xn), b=E[l][1].w[s*C+i]+B[l][1].w[i]+fdot(&R[l][1].w[i*X],x,xn), d=E[l][2].w[s*C+i]+B[l][2].w[i]+fdot(&R[l][2].w[i*X],x,xn); F[i]=fsig(a); G[i]=2*fsig(2*b)-1; Q[i]=fsig(d); cc[i]=F[i]*pc[i]+(1-F[i])*G[i]; hh[i]=Q[i]*cc[i]; } }
    float* p=&pr[t*V]; float mx=-1e9f; for(int v=0;v<V;v++){ p[v]=OB.w[v]+fdot(&O.w[v*C*L],at(h,t,0),C*L); if(p[v]>mx) mx=p[v]; } float z=0; for(int v=0;v<V;v++){ p[v]=fexp(p[v]-mx); z+=p[v]; } for(int v=0;v<V;v++){ p[v]/=z; prob[v]=p[v]; } }
  void learn(){ steps++; b1*=0.9; b2*=0.999; std::vector<float> dh(L*C,0.f),dc(L*C,0.f); // gradients flowing back from step t+1
    for(int tt=H;tt>=1;tt--){ float*p=&pr[tt*V]; float*hh=at(h,tt,0); std::vector<float> up(dh); for(int v=0;v<V;v++){ float e=p[v]-(v==ty[tt]); if(e<1e-5f&&e>-1e-5f) continue; OB.g[v]+=e; faxpy(&O.g[v*C*L],e,hh,C*L); faxpy(&up[0],e,&O.w[v*C*L],C*L); }
      std::vector<float> nh(L*C,0.f);
      for(int l=L-1;l>=0;l--){ float*F=at(gf,tt,l),*G=at(gg,tt,l),*Q=at(go,tt,l),*cc=at(c,tt,l),*pc=at(c,tt-1,l); float*x=&gx[((size_t)tt*L+l)*X]; int xn=l?X:C; int s=sy[tt];
        std::vector<float> D[3]; for(auto&v:D) v.resize(C);
        for(int i=0;i<C;i++){ float e=up[l*C+i]; float dcc=dc[l*C+i]+e*Q[i]; D[0][i]=dcc*(pc[i]-G[i])*F[i]*(1-F[i]); D[1][i]=dcc*(1-F[i])*(1-G[i]*G[i]); D[2][i]=e*cc[i]*Q[i]*(1-Q[i]); dc[l*C+i]=dcc*F[i]; }
        for(int k=0;k<3;k++) for(int i=0;i<C;i++){ float z=D[k][i]; E[l][k].g[s*C+i]+=z; B[l][k].g[i]+=z; faxpy(&R[l][k].g[i*X],z,x,xn); faxpy(&nh[l*C],z,&R[l][k].w[i*X],C); if(l) faxpy(&up[(l-1)*C],z,&R[l][k].w[i*X+C],C); } }
      dh=nh; }
    float lr=NETLR/(float)sqrt(1+steps*NETH/NETDEC)+NETLR*0.05f; float c1=(float)(1/(1-b1)),c2=(float)(1/(1-b2)); float k=1.0f; (void)k;
    for(int l=0;l<L;l++)for(int q=0;q<3;q++){ E[l][q].step(lr,c1,c2); R[l][q].step(lr,c1,c2); B[l][q].step(lr,c1,c2); } O.step(lr,c1,c2); OB.step(lr,c1,c2); }
  double nl[10]={0}; U64 nb=0; void byte(int s){ if(t>0){ int k=(int)(nb/80000); if(k<10) nl[k]-=log2((double)prob[s]+1e-12)/80000; nb++; } if(t>0){ ty[t]=s; if(t==H){ if(!frozen) learn(); for(int l=0;l<L;l++){ memcpy(at(h,0,l),at(h,H,l),C*4); memcpy(at(c,0,l),at(c,H,l),C*4); } t=0; } } forward(s); }
};
struct Model{ Net net; bool netOn=true; float lo,hiS; float nsum[2]; APM an; float ncum;
  Dial d[NC]; U32 h[NC]; std::vector<U8> buf; int c0,bit; U32 c4,c8; 
  U32 w0,w1,w2,w3; U32 sent; int wl; U32 lastPunct; U32 ind1[256]; std::vector<U32> ind2; U32 para; U32 col=0,wsh=0,quo=0;
  // match models
  struct Match{ std::vector<U32> tab; int minlen; U32 ptr; int len; int pred; U32 sm[64*2]; int si; bool on; } m[3];
  float in[NC*4+40]; int N; Mixer mx[7]; Mixer fin; float finIn[8]; float st2; float pr; APM a1,a2,a3,a4; int hits,nlo,nhi; U32 pos; float lrScale;
  int sel[7];
  void init(){
    for(int i=0;i<NC;i++){ if(!((DMASK>>i)&1)&&(i<20||((ADD>>(i-20))&1))) d[i].init(); h[i]=i; } c0=1;bit=0;c4=c8=0;w0=w1=w2=w3=0;sent=0;wl=0;lastPunct=0;para=0; memset(ind1,0,sizeof ind1); ind2.assign(65536,0);
    int ml[3]={5,9,16}; for(int k=0;k<3;k++){ m[k].tab.assign(1<<20,0); m[k].minlen=ml[k]; m[k].ptr=0; m[k].len=0; m[k].on=false; for(int i=0;i<128;i++) m[k].sm[i]=(U32)(0.5*4194303)<<10; for(int i=0;i<64;i++){ m[k].sm[i*2+0]=(U32)((0.75+0.2*i/64)*4194303)<<10; } }
    N=NC*4+3*2+1+2; net.init(); an.init(1024); nlo=0;nhi=256; N=(N+3)&~3; int sets[7]={256*4,256*8,2048,256*3,64*16,4096,256*8}; for(int i=0;i<7;i++) mx[i].init(N,sets[i],0.0025f,0.14f/ (1));
    for(int i=0;i<7;i++) for(size_t j=0;j<mx[i].w.size();j++) mx[i].w[j]=W0;
    fin.init(8,256,FINLR,1.0f/7); a1.init(256);a2.init(65536);a3.init(65536);a4.init(65536); memset(in,0,sizeof in); memset(finIn,0,sizeof finIn); pos=0; hits=0; lrScale=1; setContexts(); predict(); }
  static U32 H(U32 a,U32 b,U32 c=0,U32 e=0){ U32 r=a*0x2F0B4C47u+b*0x9E3779B1u+c*0x85EBCA6Bu+e*0xC2B2AE35u; r^=r>>15; r*=0x2545F491u; r^=r>>13; return r; }
  void setContexts(){
    U32 c1=c4&255,c2=(c4>>8)&255,c3=(c4>>16)&255; int i=0;
    h[i++]=0; h[i++]=H(1,c1); h[i++]=H(2,c4&0xffff); h[i++]=H(3,c4&0xffffff); h[i++]=H(4,c4); h[i++]=H(5,c4,c8&255); h[i++]=H(6,c4,c8&0xffff); h[i++]=H(8,c4,c8);
    h[i++]=H(9,w0,c1); h[i++]=H(10,w0,w1); h[i++]=H(11,w0,w1,w2); h[i++]=H(12,w0,w2); h[i++]=H(13,w0,w1,w2*31+w3);
    h[i++]=H(14,w0,lastPunct,sent); h[i++]=H(15,c1,ind1[c1]&0xffff); h[i++]=H(16,ind2[c4&0xffff]&0xffffff); h[i++]=H(17,c4&0xf0ffff,0);
    h[i++]=H(18,w1,c1,wl); h[i++]=H(19,c2|c3<<8,wl); h[i++]=H(20,w0,w3); h[i++]=H(21,c4&0xffffff,w1); h[i++]=H(22,c1|c2<<8,w0,w1); h[i++]=H(23,c8&0xffffff,c4,wl==0); h[i++]=H(24,sent,wl,c1); h[i++]=H(25,w1,w2); h[i++]=H(26,col<60?col:60,c1); h[i++]=H(27,wsh,c1); h[i++]=H(28,w0,quo);
    for(int k=0;k<NC;k++) h[k]=H(h[k],k+77);
  }
  void predict(){
    int j=0; hits=0;
    for(int i=0;i<NC;i++){ Dial& D=d[i]; if(i==DROP||((DMASK>>i)&1)||(i>=20&&!((ADD>>(i-20))&1))){ in[j]=in[j+1]=in[j+2]=in[j+3]=0; j+=4; D.mi=-1; D.s=0; continue; } Slot* s=D.s=D.find(H(h[i],c0,i));
      if(s->n==0){ in[j]=in[j+1]=in[j+2]=in[j+3]=0; j+=4; D.mi=-1; continue; }
      hits++; int q=(QN[s->n0>40?40:s->n0]*16+QN[s->n1>40?40:s->n1])*8+(s->last&3)+((bit>3)?4:0); D.mi=q; int p=D.map[q]>>16; 
      float a=stretch16(p), b=stretch16(s->p); float cf=(float)s->n; cf=cf>30?30:cf;
      in[j++]=a; in[j++]=b*(cf/(cf+1.5f)); in[j++]=(p-32768)*(1.0f/16384); in[j++]=(s->n0==0||s->n1==0)? a*0.5f:0; }
    int best=0;
    for(int k=0;k<3;k++){ Match& M=m[k]; M.on=false; in[j]=in[j+1]=0; if(M.len>0 && ((buf[M.ptr]+256)>>(8-bit))==c0){ int e=(buf[M.ptr]>>(7-bit))&1; int l=M.len>31?31+ (M.len>48)+(M.len>100)+(M.len>300):M.len; if(l>40)l=40; M.si=l*2; M.pred=e; M.on=true; int p=M.sm[M.si]>>16; if(p>65500)p=65500; float s=stretch16(p); in[j]=e?s:-s; in[j+1]=(e?1.f:-1.f)*(p-32768)*(1.0f/16384); if(k==0||l>best) best=l; } else M.len=0; j+=2; }
    { int mid=(nlo+nhi)/2; float a=1e-6f,b=1e-6f; for(int v=nlo;v<mid;v++)a+=net.prob[v]; for(int v=mid;v<nhi;v++)b+=net.prob[v]; float p=b/(a+b); int q=(int)(p*65535); if(q<16)q=16; if(q>65519)q=65519; float z=stretch16(q); in[j++]=z; in[j++]=(p-0.5f)*2; }
    in[j++]=0.4f; while(j<N) in[j++]=0;
    int c1=c4&255,c2=(c4>>8)&255; int lq=best==0?0:best<12?1:best<24?2:3;
    sel[0]=c0+256*lq; sel[1]=c0+256*(hits<8?0:hits<10?1:hits<12?2:hits<14?3:hits<16?4:hits<18?5:hits<20?6:7); sel[2]=c1*8+bit; sel[3]=c0+256*(wl==0?0:wl<4?1:2); if(SELN){ float a=0,b=1e-6f; int mid=(nlo+nhi)/2; for(int v=nlo;v<mid;v++)a+=net.prob[v]; for(int v=mid;v<nhi;v++)b+=net.prob[v]; int q=(int)(b/(a+b+1e-6f)*31.99f); sel[3]=q*8+bit; } sel[4]=(best>31?31:best)*2*16/1%1024; sel[4]=(best>40?40:best)*8+bit; sel[5]=(c2>>3)*128/1; sel[5]=((c2>>4)*16+(c1>>4))*8+bit; sel[6]=c0+256*(((c1>127)?1:(c1==' ')?2:(c1>='a'&&c1<='z')?3:(c1>='A'&&c1<='Z')?4:(c1==10)?5:6));
    for(int i=0;i<7;i++) finIn[i]=mx[i].dot(in,sel[i]);
    st2=fin.dot(finIn,c0); float p0=fin.pr;
    float pa=a1.pp(st2,c0), pb=a2.pp(st2,(c0|c1<<8)&0xffff), pc=a3.pp(st2,H(c0,c4&0xffff)&0xffff), pe=a4.pp(st2,H(c0,w0,c1)&0xffff);
    pr=p0*(1-0.6f*APW)+(pa*0.1f+pb*0.15f+pc*0.2f+pe*0.15f)*APW;
  }
  int p16(){ int p=(int)(pr*65536); return p<16?16:p>65520?65520:p; }
  void update(int y){
    for(int i=0;i<7;i++) mx[i].update(y,lrScale); fin.update(y,1); a1.update(y,7);a2.update(y,6);a3.update(y,6);a4.update(y,6);
    for(int i=0;i<NC;i++){ Dial& D=d[i]; Slot* s=D.s; if(!s) continue; if(D.mi>=0){ U32& v=D.map[D.mi]; int n=v&1023; int p=v>>10; p+=(int)(((y<<22)-y-p)*(1.0/(n+1.6))); if(n<ML)n++; v=((U32)p<<10)|n; }
      if(s->n<255) s->n++; int r=REC[s->n]; s->p=(U16)(s->p+((((y?65535:0)-(int)s->p)*r)>>16));
      if(y){ if(s->n1<40)s->n1++; if(s->n0>2) s->n0=(U8)((s->n0+3)/2>s->n0?s->n0:(s->n0+3)/2); } else { if(s->n0<40)s->n0++; if(s->n1>2) s->n1=(U8)((s->n1+3)/2); }
      s->last=(U8)((s->last<<1)|y); }
    for(int k=0;k<3;k++) if(m[k].on){ U32& v=m[k].sm[m[k].si]; int n=v&1023; int p=v>>10; int ok=(m[k].pred==y); p+=(int)(((ok<<22)-ok-p)*(1.0/(n+1.6))); if(n<1000)n++; v=((U32)p<<10)|n; }
    { int mid=(nlo+nhi)/2; if(y) nlo=mid; else nhi=mid; } c0=c0*2+y; bit++; if(bit==8){ if(NETC>4&&netOn) net.byte(c0&255); nlo=0;nhi=256; byteDone(c0&255); c0=1; bit=0; } predict();
  }
  void byteDone(int c){
    buf.push_back((U8)c); pos++; U32 c1=c4&255; ind1[c1]=(ind1[c1]<<8)|c; ind2[c4&0xffff]=(ind2[c4&0xffff]<<8)|c; c8=(c8<<8)|(c4>>24); c4=(c4<<8)|c;
    int lc=(c>='A'&&c<='Z')?c+32:c; bool L=(lc>='a'&&lc<='z')||c>=128&&false;
    col=c==10?0:col+1; if(c=='"') quo^=1; if(c==10) quo=0; if(c==0x9c&&((c4>>8)&0xffff)==0xe280) quo=1; if(c==0x9d&&((c4>>8)&0xffff)==0xe280) quo=0; { int k=L?((c>='A'&&c<='Z')?2:1):c==' '?3:c<128?c&31|32:4; if(k!=1||(wsh&63)!=1) wsh=(wsh<<6)|k; } if(L){ w0=H(w0,lc,3); wl++; } else if(c=='\'' && wl){ w0=H(w0,c,3); } else { if(wl){ w3=w2; w2=w1; w1=w0; sent=sent<3?sent+1:3; } w0=0; wl=0; if(c!=' '){ lastPunct=c; } if(c=='.'||c=='!'||c=='?'||c==10) sent=0; }
    if(wl==1&&L) {} 
    for(int k=0;k<3;k++){ Match& M=m[k]; int ml=M.minlen; if(M.len>0 && buf[M.ptr]==c){ M.len++; M.ptr++; if(M.len>65000)M.len=65000; } else M.len=0;
      if((int)pos>=ml){ U32 x=0; for(int i=0;i<ml;i++) x=(x+buf[pos-1-i]+1)*0x2F0B4C47u, x^=x>>13; x=(x*0x9E3779B1u)>>12; if(M.len==0){ U32 q=M.tab[x]; if(q>0){ int l=0; while(l<400&&l<(int)q&&buf[q-1-l]==buf[pos-1-l]) l++; if(l>=ml){ M.len=l; M.ptr=q; } } } M.tab[x]=pos; } }
    setContexts();
  }
};
// ---------- arithmetic coder ----------
struct Enc{ U32 a=0,b=0xffffffff; std::vector<U8> o; void bit(int y,int p){ U32 m=a+(U32)(((U64)(b-a)*p)>>16); if(y)b=m; else a=m+1; while(((a^b)&0xff000000)==0){ o.push_back(b>>24); a<<=8; b=(b<<8)|255; } }
  void done(){ // shortest byte string inside [a,b], trailing zeros implied
    for(int k=1;k<=4;k++){ U32 m=k==4?0:(0xffffffffu>>(8*k)); U32 v=(a+m<a)?0:(a+m)&~m; if(v>=a&&v<=b){ for(int i=0;i<k;i++) o.push_back(v>>(24-8*i)); break; } } while(!o.empty()&&o.back()==0) o.pop_back(); } };
struct Dec{ U32 a=0,b=0xffffffff,x=0; const U8*p,*e; Dec(const U8*s,const U8*t):p(s),e(t){ for(int i=0;i<4;i++) x=(x<<8)|nx(); } int nx(){ return p<e?*p++:0; } int bit(int pr){ U32 m=a+(U32)(((U64)(b-a)*pr)>>16); int y=x<=m; if(y)b=m; else a=m+1; while(((a^b)&0xff000000)==0){ a<<=8; b=(b<<8)|255; x=(x<<8)|nx(); } return y; } };
static std::vector<U8> rd(const char*f){ FILE*h=fopen(f,"rb"); if(!h){ fprintf(stderr,"cannot open %s\n",f); exit(1);} std::vector<U8> v; U8 b[65536]; size_t n; while((n=fread(b,1,65536,h))>0) v.insert(v.end(),b,b+n); fclose(h); return v; }
static void wr(const char*f,const std::vector<U8>&v){ FILE*h=fopen(f,"wb"); if(!h){ fprintf(stderr,"cannot write %s\n",f); exit(1);} fwrite(v.data(),1,v.size(),h); fclose(h); }

static std::string here; // folder of the program: network.bin and english.bin live next to it
static Model M;
static void feed(int y){ M.update(y); if(M.bit==0) M.lrScale=LRS*(1+D0/(1+M.pos/30000.0f)); }
static void varint(std::vector<U8>&o,size_t t){ do{ o.push_back((U8)((t&127)|(t>127?128:0))); t>>=7; }while(t); }
static bool unvar(const std::vector<U8>&b,size_t&i,size_t&n){ n=0; for(int s=0;i<b.size()&&s<57;s+=7){ U8 x=b[i++]; n|=(size_t)(x&127)<<s; if(!(x&128)) return true; } return false; }
static U32 hash(U32 r,const std::vector<U8>&x){ for(U8 b:x) r=(r^b)*16777619u; return r; }
static const size_t WARM=100000;   // the network joins for the last part of the English sample
static void pack(const std::vector<U8>&t,std::vector<U8>&o,bool sample){ Enc e; for(size_t k=0;k<t.size();k++){ if(sample) M.netOn=t.size()-k<=WARM; for(int j=7;j>=0;j--){ int y=(t[k]>>j)&1; e.bit(y,M.p16()); feed(y); } } e.done(); o.insert(o.end(),e.o.begin(),e.o.end()); }
static void unpack(const std::vector<U8>&b,size_t i,size_t n,std::vector<U8>&t,bool sample){ Dec d(b.data()+i,b.data()+b.size()); for(size_t k=0;k<n;k++){ if(sample) M.netOn=n-k<=WARM; int x=1; while(x<256){ int y=d.bit(M.p16()); feed(y); x=x*2+y; } t.push_back((U8)x); } }
int main(int c,char**v){
  std::string cmd=c>1?v[1]:""; if(c<4||(cmd!="c"&&cmd!="d"&&cmd!="sample"&&cmd!="tables")){ puts("tacho5 c input output            compress\ntacho5 d input output            restore\ntacho5 sample english.txt out    build a new english.bin"); return 1; }
  here=v[0]; size_t q=here.find_last_of("/\\"); here=q==std::string::npos?"":here.substr(0,q+1);
  initTables(); for(int i=1;i<256;i++) REC[i]=(int)(65536/(i+0.6<RL?i+0.6:RL)); REC[0]=65535; REC[1]=65535*6/10;
  std::vector<U8> in=rd(v[2]),out; size_t i=4,n=0;
  if(cmd=="d"&&(in.size()<5||in[0]!='T'||in[1]!='5'||!unvar(in,i,n))){ fprintf(stderr,"not a tacho5 file\n"); return 1; }
  M.init(); if(!M.net.load((here+"network.bin").c_str())){ fprintf(stderr,"network.bin is missing or damaged\n"); return 1; } M.net.frozen=true;
  if(cmd=="tables"){ FILE*f=fopen(v[3],"wb"); for(int i=0;i<4096;i++){ int q=(int)(ST[i]*4096); fwrite(&q,4,1,f); } for(int i=0;i<4096;i++){ int q=(int)(SQ[i]*4194304); fwrite(&q,4,1,f); } fclose(f); return 0; }
  if(cmd=="sample"){ varint(out,in.size()); pack(in,out,true); wr(v[3],out); printf("%zu -> %zu bytes\n",in.size(),out.size()); return 0; }
  std::vector<U8> eng=rd((here+"english.bin").c_str()),txt; size_t ei=0,en=0; if(!unvar(eng,ei,en)){ fprintf(stderr,"english.bin is damaged\n"); return 1; } unpack(eng,ei,en,txt,true); M.netOn=true; M.net.frozen=false;
  U32 base=hash(2166136261u,txt); auto chk=[&](const std::vector<U8>&t){ U32 h=hash(base,t); return h^(h>>16); };
  if(cmd=="c"){ U32 h=chk(in); out={'T','5',(U8)h,(U8)(h>>8)}; varint(out,in.size()); pack(in,out,false); printf("%zu -> %zu bytes, %.4f bits/byte, %zu QR codes\n",in.size(),out.size(),in.size()?8.0*out.size()/in.size():0.0,(out.size()+2952)/2953); }
  else { unpack(in,i,n,out,false); U32 h=chk(out); if((U8)h!=in[2]||(U8)(h>>8)!=in[3]){ fprintf(stderr,"check failed: damaged file, or a different network.bin or english.bin\n"); return 2; } }
  wr(v[3],out); return 0; }
