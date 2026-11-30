#include <cuda_runtime.h>
#include <cufft.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#define HD __host__ __device__
#define DEV __device__
constexpr double pi = 3.14159265358979323846;
template<class T> HD T hi(T a,T b) { return a>b?a:b; }
template<class T> HD T lo(T a,T b) { return a<b?a:b; }
template<class T> HD T clamp(T a,T b,T c) { return lo(hi(a,b),c); }
template<bool Root=false,class T> HD T inverse(T x) {
#if defined(__CUDA_ARCH__)
    T value=Root?rsqrtf(float(x)):__frcp_rn(float(x));
    if constexpr(std::is_same<T,double>::value) for(int iteration=0;iteration<2;++iteration)
        value=Root?fma(.5*value,fma(-x,value*value,1.),value):fma(value,fma(-x,value,1.),value);
    return value;
#else
    if constexpr(Root) return T(1)/sqrt(x);
    return T(1)/x;
#endif
}
template<class T> HD T positive_sqrt(T x) { return x>0?x*inverse<true>(x):T(0); }
template<class T> struct V {
    T x{},y{},z{};
    HD V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
    HD V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    HD V operator*(T s) const { return {x*s,y*s,z*s}; }
    HD V operator*(V b) const { return {x*b.x,y*b.y,z*b.z}; }
    HD T dot(V b) const { return x*b.x+y*b.y+z*b.z; }
    HD V unit() const { return *this*(T(1)/sqrt(dot(*this))); }
    template<class U> HD V<U> as() const { return {U(x),U(y),U(z)}; }
};
template<class T> struct Four {
    T t{};
    V<T> v{};
    HD Four operator+(Four b) const { return {t+b.t,v+b.v}; }
    HD Four operator-(Four b) const { return {t-b.t,v-b.v}; }
    HD Four operator*(T s) const { return {t*s,v*s}; }
    HD T flat(Four b) const { return v.dot(b.v)-t*b.t; }
};
template<class T> struct State {
    V<T> x,p;
    HD State operator+(State b) const { return {x+b.x,p+b.p}; }
    HD State operator-(State b) const { return {x-b.x,p-b.p}; }
    HD State operator*(T h) const { return {x*h,p*h}; }
    template<class U> HD State<U> as() const { return {x.template as<U>(),p.template as<U>()}; }
};

template<class T> struct Metric {
    T r,r2,rInv,inv,den,invDen,f,a; V<T> l;
    HD Metric(V<T> x,T spin):a(spin) {
        T a2=a*a, q=x.dot(x)-a2, az=a*x.z; r2=hi(T(1e-12),T(0.5)*(q+positive_sqrt(q*q+T(4)*az*az)));
        rInv=inverse<true>(r2); r=r2*rInv;
        inv=inverse(r2+a2); T z=x.z*rInv,c=a*z;
        den=r2+c*c; invDen=inverse(den); f=T(2)*r*invDen;
        l={(r*x.x-a*x.y)*inv,(r*x.y+a*x.x)*inv,z};
    }
    HD T null_dot(Four<T> u) const { return l.dot(u.v)-u.t; }
    HD T dot(Four<T> u,Four<T> v) const { return u.flat(v)+f*null_dot(u)*null_dot(v); }
    HD Four<T> lower(Four<T> u) const {
        T s=f*null_dot(u);
        return {-u.t-s,u.v+l*s};
    }
    HD T ham(State<T> y,T pt) const { T L=pt+l.dot(y.p); return T(0.5)*(y.p.dot(y.p)-pt*pt-f*L*L); }
    HD State<T> deriv(State<T> y,T pt) const {
        T L=pt+l.dot(y.p), a2=a*a, g=l.z, c=L*f;
        V<T> dr{r*y.x.x*invDen,r*y.x.y*invDen,(r2+a2)*g*invDen};
        T gradF=(T(1)*rInv-(T(2)*r-T(2)*a2*g*g*rInv)*invDen);
        T dLdr=(y.p.x*y.x.x+y.p.y*y.x.y-T(2)*r*(y.p.x*l.x+y.p.y*l.y))*inv -y.p.z*g*rInv;
        V<T> dL{(r*y.p.x+a*y.p.y)*inv,(r*y.p.y-a*y.p.x)*inv,y.p.z*rInv};
        V<T> dp=dL*c+dr*(c*(dLdr+T(0.5)*L*gradF)); dp.z-=c*L*a2*g*rInv*invDen;
        return {y.p-l*c,dp};
    }
};
template<class T> HD State<T> rk4(State<T> y,T pt,T a,T h) {
    State<T> k1=Metric<T>(y.x,a).deriv(y,pt); State<T> v=y+k1*(h*T(0.5));
    State<T> k2=Metric<T>(v.x,a).deriv(v,pt); v=y+k2*(h*T(0.5));
    State<T> k3=Metric<T>(v.x,a).deriv(v,pt); v=y+k3*h;
    State<T> k4=Metric<T>(v.x,a).deriv(v,pt); return (k1+(k2+k3)*T(2)+k4)*(h*T(1./6.));
}
DEV __noinline__ State<double> precise_increment(State<double> state,double pt,double a,double h) {
    return rk4(state,pt,a,h);
}
struct Settings {
    double mass,spin,eps,edd,tempPeak,rin,rout,opening,flare,tau,slope,plunge;
    double turbulence,winding,hot[3],boost,cameraR,inclination,azimuth,roll,fov,beta[3];
    double beam,shift,skyEuler[3],skyScale,escape,psf,ev;
    double whiteBalance,tempFalloff,exposurePercentile,asinhSoftness,asinhWhite,coreWhiten;
    double starDensity,starDiversity,galacticBand,targetOffset[2],targetRadius,targetFlux,targetKelvin;
    double returningRad,verticalCool,extinctionSlope,nirMix,toePower,chromaGamma,highlightWhiten;
    double coreH,windH,radialScale,zonalStrength,chromosphere,pan[2]; int autoExposure,targetType,exactSubrays;
    int orbit,physical,octaves,hotspot,width,height,sppMin,sppMax,aperture,tonemap,precision;
};
struct Camera { V<double> x; Four<double> u,radial,right,up; double tanHalf; };
Camera make_camera(const Settings &s) {
    double i=s.inclination*pi/180, p=s.azimuth*pi/180, r=s.cameraR, a=s.spin;
    double R=hypot(r,a), st=sin(i), ct=cos(i), cp=cos(p), sp=sin(p);
    V<double> x{R*st*cp,R*st*sp,r*ct};
    Metric<double> m(x,a);
    double om=2*a*r/(pow(r*r+a*a,2)-a*a*(r*r-2*r+a*a)*st*st);
    Four<double> u{1,{-om*x.y,om*x.x,0}};
    u=u*(1/sqrt(-m.dot(u,u)));
    Four<double> axes[]={{0,{-sp,cp,0}}, {0,{r/R*st*cp,r/R*st*sp,ct}}, {0,{R*ct*cp,R*ct*sp,-r*st}}};
    for(int i=0;i<3;++i) {
        auto projected=axes[i]+u*m.dot(axes[i],u), basis=projected;
        for(int j=0;j<i;++j) basis=basis-axes[j]*m.dot(projected,axes[j]);
        axes[i]=basis*(1/sqrt(m.dot(basis,basis)));
    }
    auto &phi=axes[0], &rad=axes[1], &theta=axes[2];
    double b2=s.beta[0]*s.beta[0]+s.beta[1]*s.beta[1]+s.beta[2]*s.beta[2], gamma=1/sqrt(1-b2);
    auto b=rad*s.beta[0]+theta*s.beta[1]+phi*s.beta[2], boost=u*gamma+b*(gamma*gamma/(1+gamma));
    for(int i=0;i<3;++i) axes[i]=axes[i]+boost*s.beta[(i+2)%3];
    double c=cos(s.roll*pi/180), sn=sin(s.roll*pi/180);
    return {x,(u+b)*gamma,rad,phi*c-theta*sn,phi*(-sn)-theta*c,tan(s.fov*pi/360)};
}
template<class T> HD State<T> launch(const Camera &c,T a,T x,T y,T &pt) {
    T norm=T(1)/sqrt(T(1)+x*x+y*y);
    Four<double> k=c.u+(c.radial-c.right*double(x)-c.up*double(y))*double(norm);
    auto cov=Metric<double>(c.x,double(a)).lower(k); pt=T(cov.t);
    return {c.x.as<T>(),cov.v.as<T>()};
}
double isco(double a) {
    double z1=1+cbrt(1-a*a)*(cbrt(1+a)+cbrt(1-a)), z2=sqrt(3*a*a+z1*z1);
    return 3+z2-copysign(sqrt(hi(0.,(3-z1)*(3+z1+2*z2))),a);
}
double flux(double r,double a,double edge) {
    if(r<=edge) return 0;
    double x=sqrt(r), x0=sqrt(edge), q=acos(a)/3;
    double roots[]{2*cos(q-pi/3),2*cos(q+pi/3),-2*cos(q)};
    double d=x-x0, integral=d-1.5*a*log1p(d/x0);
    for(double t:roots) integral-=t*(t*t-1)/4*log1p(d/(x0-t));
    return hi(0.,1.5*integral/(r*r*(x*x*x-3*x+2*a)));
}
constexpr int tableSize=4096;
constexpr double spectrumLow=500., spectrumHigh=2.e5;
struct Scene {
    Camera cam;
    double a,rh,stop,escape;
    float stable,inner,outer,opening,flare,tau,slope,plunge,winding,turbulence;
    float beam,shift,hotR,hotAngle,hotWidth,hotBoost,starScale;
    float plungeE,plungeL,tempRef,verticalCool,nirMix,tempFalloff,skyMatrix[9];
    V<float> extinction; float coreH,radialScale,zonalStrength,chromosphere,windBound;
    double panX,panY;
    float starDensity,starDiversity,galacticBand,targetSigma,targetFlux,targetKelvin;
    V<float> targetAxis,targetRight,targetUp; int targetType,canvasWidth,canvasHeight,offsetX,offsetY;
    int sense,octaves,hotspot,width,height,sppMin,sppMax,skyW,skyH,precision;
    cudaTextureObject_t sky;
    const float *temperatures; const V<float> *spectra;
};
double gaussian(double lambda,double middle,double left,double right) {
    double x=(lambda-middle)*(lambda<middle?left:right); return exp(-x*x/2);
}
V<double> cie(double l) {
    auto g=[&](double m,double a,double b) { return gaussian(l,m,a,b); };
    return {1.056*g(599.8,.0264,.0323)+.362*g(442,.0624,.0374)-.065*g(501.1,.049,.0382),
            .821*g(568.8,.0213,.0247)+.286*g(530.9,.0613,.0322), 1.217*g(437,.0845,.0278)+.681*g(459,.0385,.0725)};
}
V<double> planck(double t) {
    constexpr double nodes[]{0.,.269543155952345,.519096129206812,.730152005574049,
                             .887062599768095,.978228658146057};
    constexpr double weights[]{.272925086777901,.262804544510247,.233193764591990,
                               .186290210927734,.125580369464905,.055668567116174};
    V<double> xyz{};
    for(int j=-5;j<=5;++j) {
        int k=abs(j);
        double l=580+copysign(200*nodes[k],double(j)), b=pow(550/l,5)/expm1(1.438776877e7/(l*t));
        xyz=xyz+cie(l)*(b*weights[k]);
    }
    return xyz;
}
V<double> linear_rgb(V<double> xyz) {
    return {3.2406*xyz.x-1.5372*xyz.y-.4986*xyz.z, -.9689*xyz.x+1.8758*xyz.y+.0415*xyz.z,
            .0557*xyz.x-.2040*xyz.y+1.0570*xyz.z};
}
Scene scene_geometry(const Settings &s) {
    Scene d{};
    d.cam=make_camera(s); d.a=s.spin; d.rh=1+sqrt(1-d.a*d.a); d.stop=d.rh+s.eps;
    d.escape=s.escape; d.precision=s.precision;
    return d;
}
Scene prepare(const Settings &s,std::vector<float> &temperature,std::vector<V<float>> &spectrum) {
    Scene d=scene_geometry(s); d.stable=isco(s.spin*s.orbit);
    d.inner=s.rin>0?hi(s.rin,d.stop):s.plunge>0?d.stop:double(d.stable);
    d.outer=s.rout;
    d.coreH=s.coreH; d.radialScale=s.radialScale; d.zonalStrength=s.zonalStrength;
    d.chromosphere=s.coreH>0?s.chromosphere:0; d.panX=s.pan[0]; d.panY=s.pan[1];
    d.opening=s.coreH>0?s.windH:s.opening; d.flare=s.flare;
    d.windBound=d.opening*hi(pow(d.outer/10.,s.flare-1),pow(d.stop/10.,s.flare-1)); d.tau=s.tau; d.slope=s.slope; d.plunge=s.plunge;
    d.winding=s.winding; d.turbulence=s.turbulence; d.beam=s.beam; d.shift=s.shift;
    d.hotR=s.hot[0]; d.hotAngle=s.hot[1]*pi/180; d.hotWidth=s.hot[2]; d.hotBoost=s.boost;
    d.starScale=s.skyScale; d.sense=s.orbit; d.octaves=s.octaves; d.hotspot=s.hotspot;
    d.width=s.width; d.height=s.height; d.sppMin=s.sppMin; d.sppMax=s.sppMax;
    d.verticalCool=s.verticalCool; d.nirMix=s.nirMix; d.tempFalloff=s.tempFalloff;
    d.extinction={1.f,float(pow(630./532.,s.extinctionSlope)),float(pow(630./455.,s.extinctionSlope))};
    d.starDensity=s.starDensity; d.starDiversity=s.starDiversity; d.galacticBand=s.galacticBand;
    d.targetType=s.targetType; d.targetFlux=s.targetFlux; d.targetKelvin=s.targetKelvin;
    d.targetSigma=s.targetRadius*pi/180; auto axis=d.cam.x.unit()*(-1.); double azCam=s.azimuth*pi/180;
    V<double> right{-sin(azCam),cos(azCam),0};
    right=(right-axis*axis.dot(right)).unit();
    V<double> up{axis.y*right.z-axis.z*right.y,axis.z*right.x-axis.x*right.z, axis.x*right.y-axis.y*right.x};
    up=up*(-1.);
    d.targetAxis=(axis+right*tan(s.targetOffset[0]*pi/180)+up*tan(s.targetOffset[1]*pi/180))
        .unit().as<float>();
    d.targetRight=right.as<float>(); d.targetUp=up.as<float>();
    double a=s.spin*s.orbit, r=d.stable, x=sqrt(r), denom=pow(r,.75)*sqrt(x*x*x-3*x+2*a);
    d.plungeE=(x*x*x-2*x+a)/denom; d.plungeL=s.orbit*(r*r-2*a*x+a*a)/denom;
    double edge=hi(double(d.inner),r), peak=0; temperature.resize(tableSize);
    for(int j=0;j<tableSize;++j) {
        double radius=edge+(d.outer-edge)*double(j)/(tableSize-1), f=flux(radius,a,edge);
        temperature[j]=pow(f,.25); peak=hi(peak,double(temperature[j]));
    }
    constexpr double G=6.67430e-11,c=299792458.,sun=1.98847e30, mp=1.67262192369e-27;
    constexpr double sigmaT=6.6524587321e-29,sigmaSB=5.670374419e-8;
    double mass=s.mass*sun, rg=G*mass/(c*c), mdot=s.edd*4*pi*G*mass*mp/(0.1*c*sigmaT);
    double scale=s.physical?pow(mdot*c*c/(4*pi*rg*rg*sigmaSB),.25):s.tempPeak/peak;
    d.tempRef=peak*scale;
    for(int j=0;j<tableSize;++j) {
        double radius=edge+(d.outer-edge)*double(j)/(tableSize-1), disk=temperature[j]/peak;
        double returning=s.returningRad*pow(radius/(1.5*edge),s.coreH>0?-.55:-.46)*(-expm1(-(radius-edge)/.35));
        temperature[j]=d.tempRef*sqrt(sqrt(pow(disk,4)+pow(returning,4)));
    }
    const V<double> lum{.2126,.7152,.0722};
    auto white=linear_rgb(planck(s.whiteBalance)); white=white*(1/white.dot(lum));
    spectrum.resize(2*tableSize); const double norm=planck(s.coreH>0?2300.:2850.).y;
    for(int j=0;j<tableSize;++j) {
        double t=spectrumLow*pow(spectrumHigh/spectrumLow,double(j)/(tableSize-1));
        auto rgb=linear_rgb(planck(t));
        spectrum[tableSize+j]={float(hi(0.,rgb.x/norm)),float(hi(0.,rgb.y/norm)),float(hi(0.,rgb.z/norm))};
        rgb={hi(0.,rgb.x/white.x),hi(0.,rgb.y/white.y),hi(0.,rgb.z/white.z)};
        spectrum[j]=(rgb*(1/hi(1e-20,rgb.dot(lum)))).as<float>();
    }
    double az=s.skyEuler[2]*pi/180, ay=s.skyEuler[1]*pi/180, ax=s.skyEuler[0]*pi/180;
    double cz=cos(az),sz=sin(az),cy=cos(ay),sy=sin(ay),cx=cos(ax),sx=sin(ax);
    double rotation[]{cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,sz*cy, sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,-sy,cy*sx,cy*cx};
    for(int j=0;j<9;++j) d.skyMatrix[j]=rotation[j];
    return d;
}
HD unsigned hash(unsigned x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
DEV float random01(unsigned seed) { return (hash(seed)>>8)*0x1p-24f; }
DEV float smooth(float t) { return t*t*t*(t*(t*6-15)+10); }
DEV float lerp(float a,float b,float t) { return fmaf(t,b-a,a); }
template<int BasePeriod=0> DEV float noise(float x,float y,float z,int octave=0) {
    static_assert(BasePeriod>=0 && (BasePeriod&(BasePeriod-1))==0,"azimuthal period must be a power of two");
    int period=BasePeriod<<octave; int ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z));
    x-=ix; y-=iy; z-=iz;
    float f[8];
    for(int v=0;v<8;++v) {
        int dx=v&1,dy=(v>>1)&1,dz=v>>2, row=iy+dy;
        if(period) row&=period-1;
        unsigned h=hash(unsigned(ix+dx)*0x9e3779b9u^unsigned(row)*0x85ebca6bu^unsigned(iz+dz)*0xc2b2ae35u);
        float gx=x-dx,gy=y-dy,gz=z-dz, u=(h&8)?gy:gx, w=(h&8)?gz:((h&4)?gz:gy);
        f[v]=((h&1)?-u:u)+((h&2)?-w:w);
    }
    float tx=smooth(x),ty=smooth(y),tz=smooth(z);
    return lerp(lerp(lerp(f[0],f[1],tx),lerp(f[2],f[3],tx),ty), lerp(lerp(f[4],f[5],tx),lerp(f[6],f[7],tx),ty),tz);
}
DEV float omega(float r,const Scene &s) { return s.sense/(r*sqrtf(r)+s.sense*float(s.a)); }
DEV float height(float r,const Scene &s) { return s.opening*r*powf(r/10.f,s.flare-1.f); }
DEV float local_energy(State<float> y,float pt,const Metric<float> &m,const Scene &s) {
    V<float> x=y.x;
    Four<float> radial{0,{x.x*m.r*m.inv,x.y*m.r*m.inv,m.l.z}};
    Four<float> az{0,{-x.y,x.x,0}}, time{1,{}};
    Four<float> u=time+az*omega(m.r,s);
    if(m.r<s.stable) {
        float a=s.a,r=m.r,delta=r*r-2*r+a*a,l=s.plungeL,e=s.plungeE, P=(r*r+a*a)*e-a*l, D=l-a*e;
        float ur=-sqrtf(hi(0.f,P*P-delta*(r*r+D*D)))/(r*r);
        float gtt=m.dot(time,time), gtp=m.dot(time,az), gpp=m.dot(az,az);
        float covT=-e-ur*m.dot(radial,time), covP=l-ur*m.dot(radial,az), det=gtt*gpp-gtp*gtp;
        u=time*((gpp*covT-gtp*covP)/det)+az*((gtt*covP-gtp*covT)/det)+radial*ur;
    }
    float norm=-m.dot(u,u);
    if(norm<=0) {
        float om=-m.dot(time,az)/m.dot(az,az); u=time+az*om; norm=-m.dot(u,u);
    }
    return -(pt*u.t+y.p.dot(u.v))/sqrtf(norm);
}
struct Color { V<float> rgb{},transmission{1.f,1.f,1.f}; };
DEV float maximum(V<float> color) { return hi(color.x,hi(color.y,color.z)); }
DEV bool clip_span(float a,float b,float lower,float upper,float &t0,float &t1) {
    float d=b-a;
    if(d==0) return a>=lower && a<=upper;
    float p=(lower-a)/d,q=(upper-a)/d; t0=hi(t0,lo(p,q));
    t1=lo(t1,hi(p,q)); return t1>t0;
}
DEV V<float> spectral_sample(const V<float> *table,float temp) {
    float u=clamp(log2f(temp/float(spectrumLow))/log2f(float(spectrumHigh/spectrumLow)),0.f,1.f) *(tableSize-1);
    int k=lo(int(u),tableSize-2); return table[k]+(table[k+1]-table[k])*(u-k);
}
DEV V<float> chromaticity(const Scene &s,float temp) { return spectral_sample(s.spectra,temp); }
DEV void emit_disk(Color &out,const Scene &s,float temp,float energy,float optical,float shock) {
    V<float> tau=s.extinction*optical;
    V<float> alpha{-expm1f(-tau.x),-expm1f(-tau.y),-expm1f(-tau.z)};
    if(temp>0) {
        float g=1/energy, observed=temp*powf(g,s.shift), ratio=temp/s.tempRef;
        float power=s.tempFalloff==1.f?ratio*ratio*ratio*ratio:powf(ratio,4*s.tempFalloff);
        float thermal=power*powf(g,s.beam); V<float> visible=spectral_sample(s.spectra+tableSize,observed);
        V<float> emission=visible*(1-s.nirMix)+chromaticity(s,observed)*(thermal*s.nirMix);
        emission=emission+V<float>{1.55f,.08f,.52f}*(thermal*s.chromosphere*shock);
        out.rgb=out.rgb+emission*out.transmission*alpha;
    }
    out.transmission=out.transmission*(V<float>{1,1,1}-alpha);
}
DEV float disk_temperature(const Scene &s,float r,float edge) {
    float part=clamp((r-edge)/(s.outer-edge),0.f,1.f)*(tableSize-1); int ix=lo(int(part),tableSize-2);
    return lerp(s.temperatures[ix],s.temperatures[ix+1],part-ix);
}
DEV float hotspot_gain(const Scene &s,float r,V<float> x,float phi) {
    float d2=r*r+s.hotR*s.hotR-2*r*s.hotR*cosf(phi-s.hotAngle)+x.z*x.z;
    return 1+(s.hotBoost-1)*expf(-d2/(2*s.hotWidth*s.hotWidth));
}
DEV float midplane_temperature(const Scene &s,float r,V<float> x,float phi) {
    if(r<s.stable) return 2400.f;
    float temp=disk_temperature(s,r,hi(s.stable,s.inner));
    return s.hotspot?temp*hotspot_gain(s,r,x,phi):temp;
}
DEV void sample_mhd_structure(float r,float phi,float z,const Scene &s,
                              float &zonalRing,float &shockSheet,float &coldDust) {
    float lr=logf(r),turn=float(2*pi), om=omega(r,s);
    float z1=noise(18*lr,.3f,.7f), z2=noise(48*lr+3.1f,1.7f,.2f); float z3=noise(118*lr+7.4f,2.9f,1.1f);
    zonalRing=exp2f(s.zonalStrength*(.48f*z1+.34f*z2+.18f*z3)); float shear=(phi-.35f*s.winding*om)/turn+128.f;
    float wx=noise<16>(14*lr,16*shear,1.5f*z), wy=noise<16>(14*lr+5.2f,16*shear+8,1.5f*z+3.1f);
    float u=38*lr+1.35f*wx,v=32*((phi-s.winding*om+.048f*wy)/turn+128.f),w=3.8f*z;
    float fbm=0,ridge=0,amp=.54f;
    for(int j=0;j<s.octaves;++j) {
        float n=noise<32>(u,v,w,j); fbm+=amp*n;
        float sheet=hi(0.f,1-2.25f*fabsf(n)); ridge+=amp*sheet*sheet;
        u=2.07f*u+4.3f; v*=2; w=2.05f*w+1.9f; amp*=.54f;
    }
    shockSheet=ridge*s.turbulence; coldDust=clamp(.52f-1.15f*fbm+.42f*wx,0.f,1.6f);
}
DEV void sample_thin_layer(State<float> y,float pt,float length,bool wind,const Scene &s,Color &out) {
    Metric<float> m(y.x,float(s.a));
    float r=m.r;
    if(r<s.inner || r>=s.outer) return;
    float phi=atan2f(y.x.y,y.x.x), H=wind?height(r,s):0, z=wind?y.x.z/H:0;
    if(wind && (fabsf(z)>=1 ||
       noise<16>(17.f*logf(r)+4.2f,(phi-s.winding*omega(r,s))*float(16/(2*pi)),2.1f*z+1.7f)<=.24f)) return;
    float zr,shock,dust;
    sample_mhd_structure(r,phi,z,s,zr,shock,dust);
    if(wind && shock<=.24f) return;
    float excess=hi(0.f,r-s.stable)/s.radialScale, onset=smooth(clamp((r-s.stable)/.1f,0.f,1.f));
    if(r<s.stable) onset=s.plunge;
    float density=zr*(.18f+4*shock)*expf(-excess*sqrtf(excess))*onset;
    float energy=local_energy(y,pt,m,s);
    if(!(energy>0) || !isfinite(energy)) return;
    float temp=midplane_temperature(s,r,y.x,phi); float optical=s.tau*density*powf(r/s.stable,-s.slope);
    if(wind) {
        bool cold=dust>.53f; temp*=cold?.38f:1.12f+.42f*shock;
        optical*=length*energy/H*(cold?.42f:.12f)*(shock-.24f);
        if(cold) shock=0;
    } else {
        temp*=.72f+.62f*shock; optical*=s.coreH/.0032f*energy/hi(fabsf(y.p.z),1e-7f);
    }
    emit_disk(out,s,temp,energy,optical,shock);
}
DEV void integrate_wind(State<float> a,State<float> delta,float r0,float r1,float pt,float h,
                        float loT,float hiT,const Scene &s,Color &out) {
    if(s.opening==0 || !(hiT>loT) || maximum(out.transmission)<1e-5f) return;
    float t0=loT,t1=hiT, z0=a.x.z/height(r0,s), z1=(a.x.z+delta.x.z)/height(r1,s);
    if(!clip_span(r0,r1,s.inner,s.outer,t0,t1) || !clip_span(z0,z1,-1,1,t0,t1)) return;
    constexpr int pieces=3; float span=(t1-t0)/pieces;
    for(int i=0;i<pieces;++i) { float t=t0+(i+.5f)*span; sample_thin_layer(a+delta*t,pt,h*span,true,s,out); }
}
DEV __noinline__ void transfer_thin_core(State<float> a,State<float> b,float r0,float r1,
                                        float h,float pt,const Scene &s,Color &out) {
    if(lo(r0,r1)>=s.outer || hi(r0,r1)<=s.inner || maximum(out.transmission)<1e-5f) return;
    State<float> delta=b-a;
    if((a.x.z>=0)!=(b.x.z>=0)) {
        float crossing=a.x.z/(a.x.z-b.x.z); integrate_wind(a,delta,r0,r1,pt,h,0,crossing,s,out);
        sample_thin_layer(a+delta*crossing,pt,0,false,s,out); integrate_wind(a,delta,r0,r1,pt,h,crossing,1,s,out);
    } else if(lo(fabsf(a.x.z),fabsf(b.x.z))<s.windBound*hi(r0,r1)) {
        integrate_wind(a,delta,r0,r1,pt,h,0,1,s,out);
    }
}
DEV __noinline__ void transfer(State<float> a,State<float> b,float r0,float r1,float h,float pt,
                              const Scene &s,Color &out) {
    if(s.coreH>0) { transfer_thin_core(a,b,r0,r1,h,pt,s,out); return; }
    float lower=s.inner;
    if(lo(r0,r1)>=s.outer || hi(r0,r1)<=lower || maximum(out.transmission)<1e-5f) return;
    float t0=0,t1=1,len=0,edge=hi(s.stable,s.inner); int pieces=1;
    if(s.opening==0) {
        if((a.x.z>=0)==(b.x.z>=0)) return;
        t0=t1=a.x.z/(a.x.z-b.x.z);
    } else {
        float broad=hi(r0,r1)*s.opening*(s.flare<1?1.6f:4.5f);
        if(lo(a.x.z,b.x.z)>broad || hi(a.x.z,b.x.z)<-broad) return;
        float z0=a.x.z/height(r0,s), z1=b.x.z/height(r1,s);
        if(!clip_span(r0,r1,lower,s.outer,t0,t1) || !clip_span(z0,z1,-1,1,t0,t1)) return;
        pieces=3; len=h*(t1-t0)/pieces;
    }
    for(int j=0;j<pieces;++j) {
        float jitter=.14f*sinf(a.x.x+1.618f*a.x.y+2.39996f*j), t=lerp(t0,t1,(j+.5f+jitter)/pieces);
        State<float> y=a+(b-a)*t;
        Metric<float> m(y.x,float(s.a));
        float r=m.r;
        if(r<=lower || r>=s.outer) continue;
        float temp=disk_temperature(s,r,edge);
        if(r<s.stable) temp=2400.f;
        float energy=local_energy(y,pt,m,s);
        if(!(energy>0) || !isfinite(energy)) continue;
        float phi=0;
        if(s.turbulence>0 || s.hotspot) phi=atan2f(y.x.y,y.x.x);
        float taper=.5f-.5f*cosf(float(pi)*clamp((s.outer-r)/(.14f*s.outer),0.f,1.f));
        float density=1.f, z=0.f;
        if(s.opening>0) {
            z=clamp(y.x.z/height(r,s),-1.f,1.f); density=.8359191f*expf(-2.f*z*z);
            if(r>=s.stable) temp*=1-s.verticalCool*powf(fabsf(z),1.6f);
        }
        if(s.turbulence>0) {
            const float turn=float(2*pi); float shear=(phi-s.winding*omega(r,s))/turn+100.f, logr=logf(r);
            float warp=.52f*noise<8>(6.5f*logr,(phi+float(pi))*8/turn,.5f);
            float x=34.f*logr+.75f*warp, y=64.f*shear, zNoise=3.4f*z; float fbm=0,ridge=0,amp=.56f;
            for(int k=0;k<s.octaves;++k) {
                float cell=noise<64>(x,y,zNoise,k); fbm+=amp*cell; ridge+=amp*(.45f-fabsf(cell));
                x=2.05f*x+7.1f; y*=2; zNoise=2*zNoise+3.7f; amp*=.53f;
            }
            float fine=noise<16>(92.f*logr+.2f*warp,16.f*shear,z), turb=.46f*fbm+.36f*ridge+.18f*fine;
            density*=exp2f(5.4f*s.turbulence*turb);
            if(r>=s.stable) temp*=exp2f(.56f*s.turbulence*turb);
        }
        if(s.hotspot && r>=s.stable) temp*=hotspot_gain(s,r,y.x,phi);
        float optical=s.tau*powf(r/s.stable,-s.slope)*taper*density;
        if(r<s.stable) optical*=s.plunge;
        optical*=s.opening>0?len*energy/height(r,s):energy/hi(fabsf(y.p.z),1e-7f);
        emit_disk(out,s,temp,energy,optical,0);
    }
}
DEV void cubic(float t,float (&w)[4]) {
    float t2=t*t,t3=t2*t; w[0]=-.5f*t+t2-.5f*t3; w[1]=1-2.5f*t2+1.5f*t3;
    w[2]=.5f*t+2*t2-1.5f*t3; w[3]=-.5f*t2+.5f*t3;
}
DEV V<float> cross(V<float> a,V<float> b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
struct CubeFace { int id; float u,v,jacobian; V<float> w,up,right; };
DEV CubeFace cube_face(V<float> d) {
    float ax=fabsf(d.x),ay=fabsf(d.y),az=fabsf(d.z);
    if(ax>=ay && ax>=az) {
        float sign=copysignf(1,d.x);
        return {d.x<0?1:0,d.y/ax,d.z/ax,ax*ax*ax,{sign,0,0},{0,0,1},{0,1,0}};
    }
    if(ay>=az) {
        float sign=copysignf(1,d.y);
        return {d.y<0?3:2,d.x/ay,d.z/ay,ay*ay*ay,{0,sign,0},{0,0,1},{1,0,0}};
    }
    float sign=copysignf(1,d.z);
    return {d.z<0?5:4,d.x/az,d.y/az,az*az*az,{0,0,sign},{0,1,0},{1,0,0}};
}
DEV V<float> star_spectrum(const Scene &s,unsigned seed,float g) {
    float u=random01(seed+3),q=random01(seed+4),temp;
    constexpr float2 ranges[]={{5200,7200},{10500,26000},{3600,4800},{2550,3400}};
    const auto range=ranges[u<.54f?0:u<.76f?1:u<.92f?2:3];
    temp=lerp(range.x,range.y,q);
    temp=5800.f*powf(temp/5800.f,s.starDiversity); return chromaticity(s,temp*g);
}
DEV V<float> procedural_stars(const Scene &s,V<float> d,float g) {
    CubeFace face=cube_face(d);
    V<float> rgb{};
    constexpr int grid[]{2800,1250,520,210};
    constexpr float baseChance[]{.028f,.012f,.014f,.0085f};
    constexpr float brightness[]{.78f,2.9f,12.f,44.f};
    float gal=.48f+1.10f*expf(-fabsf(d.z)*5.f);
    for(int k=0;k<4;++k) {
        int n=grid[k]; float chance=baseChance[k]*s.starDensity*(k<2?gal:.68f+.55f*gal);
        float x=(face.u+1)*(.5f*n),y=(face.v+1)*(.5f*n), cell=2.f/n; int ix=int(x),iy=int(y);
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            int i=ix+dx,j=iy+dy, id=face.id;
            CubeFace cellFace=face;
            if(i<0 || j<0 || i>=n || j>=n) {
                cellFace=cube_face((face.w+face.right*((i+.5f)*cell-1)+face.up*((j+.5f)*cell-1)).unit());
                id=cellFace.id; i=clamp(int((cellFace.u+1)*(.5f*n)),0,n-1);
                j=clamp(int((cellFace.v+1)*(.5f*n)),0,n-1);
            }
            unsigned seed=hash(unsigned(i)*0x9e3779b9u^unsigned(j)*0xc2b2ae35u
                             ^unsigned(8*id+k+1)*0x85ebca6bu);
            if((seed>>8)*0x1p-24f>=chance) continue;
            float sx=(i+.10f+.80f*random01(seed+1))*cell-1, sy=(j+.10f+.80f*random01(seed+2))*cell-1;
            float q=random01(seed+7);
            float core=k==0?.105f:k==1?.088f:k==2?.068f*(.70f+.75f*q*q):.042f*(.72f+.68f*q);
            float sigma=core*cell*sqrtf(cellFace.jacobian), maxAngle=sigma*(k<2?3.6f:5.6f);
            if(id==face.id && (fabsf(sx-face.u)>3.2f*maxAngle || fabsf(sy-face.v)>3.2f*maxAngle)) continue;
            auto center=(cellFace.w+cellFace.right*sx+cellFace.up*sy).unit(); V<float> delta=d-center;
            float d2=delta.dot(delta)/(sigma*sigma);
            if(d2>(k<2?12.96f:31.36f)) continue;
            float f=random01(seed+11), peak=brightness[k]*lerp(.42f,1.65f,f*f);
            float profile=expf(-.5f*d2)+(k>=2?(k==3?.13f:.075f)*powf(1+d2/2.2f,-2.f):0.f);
            rgb=rgb+star_spectrum(s,seed,g)*(peak*profile);
        }
    }
    return rgb;
}
DEV V<float> sky_nebula(V<float> d,float scale) {
    if(scale<=0) return {};
    float plane=expf(-fabsf(d.z)*7.5f), wide=expf(-fabsf(d.z)*2.4f);
    if(plane<.002f && wide<.02f) return {};
    float warp=.35f*noise(d.x*3.2f,d.y*3.2f,d.z*3.2f);
    float n1=noise(d.x*5.5f+warp,d.y*5.5f-warp,d.z*9.f), n2=noise(d.x*14.f,d.y*14.f,d.z*20.f);
    float fine=noise(d.x*34.f,d.y*34.f,d.z*42.f)+.45f*noise(d.x*72.f,d.y*72.f,d.z*88.f);
    float rift=noise(d.x*9.f+3.1f,d.y*9.f-2.4f,d.z*16.f);
    float lane=smooth(clamp(.58f+1.35f*rift+.38f*fine,0.f,1.f));
    float h2=powf(hi(0.f,.29f+1.22f*n1+.58f*n2+.24f*fine),2.6f)*lane*(.76f*plane+.24f*wide);
    float refl=powf(hi(0.f,.25f-1.12f*n1+.85f*n2+.28f*fine),2.7f)*lane*(.52f*plane+.48f*wide);
    return (V<float>{.86f,.19f,.31f}*h2+V<float>{.13f,.38f,.76f}*refl)*scale;
}
DEV V<float> lens_source(const Scene &s,V<float> direction,float g) {
    if(s.targetType==0 || s.targetFlux==0) return {};
    if(direction.dot(s.targetAxis)<.94f) return {};
    V<float> delta=direction-s.targetAxis;
    float u=delta.dot(s.targetRight)/s.targetSigma,v=delta.dot(s.targetUp)/s.targetSigma;
    float r2=delta.dot(delta)/(s.targetSigma*s.targetSigma);
    if(r2>36.f) return {};
    if(s.targetType==1) {
        float cl=hi(0.f,.55f+noise(4.5f*u,4.5f*v,.6f)+.5f*noise(11.f*u,11.f*v,1.9f));
        float core=expf(-2.6f*r2), halo=expf(-.55f*r2)*(.38f+.62f*cl);
        return (chromaticity(s,4600.f*g)*core+chromaticity(s,s.targetKelvin*g)*halo)*s.targetFlux;
    }
    if(s.targetType==2) return chromaticity(s,s.targetKelvin*g)*(s.targetFlux*powf(1+r2,-2.3f));
    if(s.targetType==3) {
        float f1=hi(0.f,.58f+noise(3.2f*u,3.2f*v,.7f)+.48f*noise(7.5f*u,7.5f*v,1.8f));
        float f2=hi(0.f,.52f-noise(3.8f*u+2.f,3.8f*v-1.f,1.3f)+.45f*noise(9.f*u,9.f*v,2.7f));
        float env=expf(-.42f*r2)*s.targetFlux;
        return (V<float>{1.15f,.24f,.38f}*f1+chromaticity(s,s.targetKelvin*g)*(.75f*f2))*env;
    }
    float u1=u-.32f,u2=u+.32f,v1=v-.13f,v2=v+.13f;
    float primary=expf(-2.6f*(u1*u1+v1*v1)), companion=.58f*expf(-3.6f*(u2*u2+v2*v2));
    return (chromaticity(s,s.targetKelvin*g)*primary+chromaticity(s,4300.f*g)*companion)*s.targetFlux;
}
DEV __noinline__ V<float> sky_color(const Scene &s,V<float> n,float pt) {
    if(s.starScale==0) return {};
    const float *m=s.skyMatrix;
    V<float> d{V<float>{m[0],m[1],m[2]}.dot(n),V<float>{m[3],m[4],m[5]}.dot(n),V<float>{m[6],m[7],m[8]}.dot(n)};
    float g=-1/pt;
    V<float> rgb=V<float>{.0010f,.0008f,.0022f}+procedural_stars(s,d,g)+sky_nebula(d,s.galacticBand);
    if(s.sky) {
        float az=atan2f(d.y,d.x)/float(2*pi), lat=asinf(clamp(d.z,-1.f,1.f))/float(pi);
        V<float> catalog{};
        float u=(.5f-az)*s.skyW-.5f,v=(.5f-lat)*s.skyH-.5f; float wx[4],wy[4], px=floorf(u),py=floorf(v);
        cubic(u-px,wx); cubic(v-py,wy);
        for(int j=0;j<4;++j) for(int i=0;i<4;++i) {
            float4 col=tex2D<float4>(s.sky,(px+i-.5f)/s.skyW,(py+j-.5f)/s.skyH);
            catalog=catalog+V<float>{col.x,col.y,col.z}*(wx[i]*wy[j]);
        }
        rgb=rgb+V<float>{hi(0.f,catalog.x),hi(0.f,catalog.y),hi(0.f,catalog.z)};
    }
    rgb=rgb+lens_source(s,n,g); return rgb*(s.starScale*g*g*g*g);
}
struct Transport {
    V<float> rgb,direction,transmission{1,1,1};
    float pt=0; int end=0; bool critical=false,retried=false;
};
template<class T> struct Ray : Transport { T nearest,error,worstRadius; };

DEV __noinline__ bool capture_without_emission(State<double> y,double pt,const Scene &s) {
    Metric<double> m(y.x,s.a);
    double sinTheta=sqrt(hi(0.,1-m.l.z*m.l.z));
    if(sinTheta<1e-6 || pt>=0) return false;
    double E=-pt,L=y.x.x*y.p.y-y.x.y*y.p.x,a=s.a;
    double pTheta=m.l.z*(y.x.x*y.p.x+y.x.y*y.p.y)/sinTheta-m.r*sinTheta*y.p.z;
    double q=pTheta*pTheta+m.l.z*m.l.z*(L*L/(sinTheta*sinTheta)-a*a*E*E);
    double K=q+(L-a*E)*(L-a*E), r0=s.rh,r1=m.r, span=r1-r0;
    auto potential=[&](double r) {
        double P=E*(r*r+a*a)-a*L; return P*P-(r*r-2*r+a*a)*K;
    };
    auto derivative=[&](double r) {
        return 4*E*r*(E*(r*r+a*a)-a*L)-2*(r-1)*K;
    };
    double b0=potential(r0),b4=potential(r1),d0=derivative(r0), dd0=4*E*(E*(3*r0*r0+a*a)-a*L)-2*K;
    double margin=1e-5*E*E*r1*r1*r1*r1;
    return b0>margin && b0+span*d0/4>margin && b0+span*d0/2+span*span*dd0/12>margin &&
           b4-span*derivative(r1)/4>margin && b4>margin;
}

template<class T,bool Diagnostic,bool Tight=Diagnostic,int MaxSteps=32768>
DEV Ray<T> trace(const Scene &s,T sx,T sy) {
    T pt,a=T(s.a);
    State<T> y=launch(s.cam,a,sx,sy,pt),rem{};
    Color color;
    T nearest=T(1e9),error=0,worstRadius=0,exit=T(s.escape);
    if constexpr(!Diagnostic) exit=hi(exit,T(512));
    float winding=0;
    V<float> lastDirection{},escapeDirection{};
    bool directionTracked=false; [[maybe_unused]] int end=0;
    for(int step=0;step<MaxSteps;++step) {
        Metric<T> m(y.x,a);
        T r=m.r, L=pt+m.l.dot(y.p); V<T> vel=y.p-m.l*(m.f*L); nearest=lo(nearest,r);
        if constexpr(Diagnostic) {
            auto compensated=y.template as<double>()-rem.template as<double>();
            double residual=abs(Metric<double>(compensated.x,s.a).ham(compensated,double(pt)))
                /(double(pt)*double(pt));
            if(residual>error) { error=residual; worstRadius=r; }
        }
        if(r<=T(s.stop)) { end=-1; break; }
        if(r>=exit && y.x.dot(vel)<0) {
            end=1;
            if constexpr(!Diagnostic) escapeDirection=vel.template as<float>().unit()*(-1.f);
            break;
        }
        if(!Diagnostic && maximum(color.transmission)<1e-5f) { end=2; break; }
        T speed=hi(T(.1),positive_sqrt(vel.dot(vel))), scale=hi(r-T(s.rh),T(.30)*r);
        T factor=r<T(4.2)?T(.012):r<T(6)?T(.018):Tight?T(.020):r<T(8)?T(.036):r<T(60)?T(.058):T(.075);
        if constexpr(!Diagnostic) {
            if(r<T(25)) {
                auto direction=vel.template as<float>()*(1.f/float(speed));
                if(directionTracked && winding<1.61f) {
                    auto d=cross(lastDirection,direction); winding+=sqrtf(d.dot(d));
                }
                lastDirection=direction; directionTracked=true;
            }
            if(r<T(6.2) && r<T(s.inner) && (step%8==0)) {
                V<T> dr{r*y.x.x/m.den,r*y.x.y/m.den,(m.r2+a*a)*m.l.z/m.den};
                if(dr.dot(vel)>0 && capture_without_emission(y.template as<double>(),pt,s)) {
                    nearest=T(s.rh); end=-1; break;
                }
            }
        }
        T h=factor*scale*(T(1)+T(.025)*r); h=lo(h,T(Tight?.13:.165)*r)/speed;
        if constexpr(!Diagnostic) {
            if(s.opening>0 && r<T(s.outer*1.35f) && abs(y.x.z)<T(s.coreH>0?1.5f*s.windBound:s.opening*5)*r) {
                float H=height(float(r),s);
                h=lo(h,hi(T(.26f*H),abs(y.x.z)-T(.75f*H))/(abs(vel.z)+T(.025)*speed));
            }
        }
        State<T> delta;
        if constexpr(std::is_same<T,float>::value) {
            if(s.precision==0 && r<T(5.2))
                delta=precise_increment(y.template as<double>()-rem.template as<double>(),double(pt),s.a,-double(h))
                    .template as<float>();
            else delta=rk4(y,pt,a,-h);
        } else delta=rk4(y,pt,a,-h);
        State<T> inc=delta-rem, next=y+inc; rem=(next-y)-inc;
        if constexpr(!Diagnostic) {
            if(s.tau>0 && r<T(s.outer)+h*speed) {
                T rNext=Metric<T>(next.x,a).r;
                if(rNext<T(s.stop) && r>rNext) {
                    T f=(r-T(s.stop))/(r-rNext);
                    transfer(y.template as<float>(),(y+(next-y)*f).template as<float>(),
                             float(r),float(s.stop),float(h*f),float(pt),s,color);
                } else transfer(y.template as<float>(),next.template as<float>(),float(r),
                                float(rNext),float(h),float(pt),s,color);
            }
        }
        y=next;
    }
    return {{color.rgb,escapeDirection,color.transmission,float(pt),end,nearest<T(6.2) || winding>1.6f},
            nearest,error,worstRadius};
}
struct Tile { int x,y; };
template<class T,int MaxSteps=32768> DEV Transport trace_pixel(const Scene &s,T x,T y) {
    T pitch=2*T(s.cam.tanHalf)/s.canvasWidth;
    return trace<T,false,false,MaxSteps>(s,(x+T(s.offsetX)-T(s.canvasWidth)*T(.5))*pitch+T(s.panX),
                                       (T(s.canvasHeight)*T(.5)-T(s.offsetY)-y)*pitch+T(s.panY));
}
DEV __noinline__ Transport retry_path(const Scene &s,double x,double y) {
    auto ray=trace_pixel<double,262144>(s,x,y); ray.retried=true; return ray;
}
template<class T> DEV Transport solve_path(const Scene &s,float x,float y) {
    auto ray=trace_pixel(s,T(x),T(y)); return ray.end==0?retry_path(s,x,y):ray;
}
DEV Transport mix_transport(Transport a,Transport b,float t) {
    return {a.rgb+(b.rgb-a.rgb)*t, a.direction+(b.direction-a.direction)*t,
            a.transmission+(b.transmission-a.transmission)*t,lerp(a.pt,b.pt,t),
            a.end,a.critical || b.critical};
}
struct Footprint {
    Transport a,b,c,d;
    DEV Transport sample(float u,float v) const {
        return mix_transport(mix_transport(a,b,u),mix_transport(c,d,u),v);
    }
    DEV bool agrees() const {
        return a.end!=0 && a.end==b.end && a.end==c.end && a.end==d.end &&
               a.critical==b.critical && a.critical==c.critical && a.critical==d.critical;
    }
};
DEV float max_channel(V<float> rgb) { return hi(fabsf(rgb.x),hi(fabsf(rgb.y),fabsf(rgb.z))); }
DEV bool transport_close(Transport prediction,Transport actual) {
    return actual.end==prediction.end && actual.critical==prediction.critical &&
           max_channel(actual.transmission-prediction.transmission)<.0025f &&
           max_channel(actual.rgb-prediction.rgb)<.0035f*max_channel(actual.rgb)+.000035f &&
           (actual.end!=1 || max_channel(actual.direction-prediction.direction)<.000006f);
}
DEV V<float> shade(const Scene &s,Transport ray) {
    return ray.end==1 && s.starScale>0 ?ray.rgb+sky_color(s,ray.direction.unit(),ray.pt)*ray.transmission:ray.rgb;
}
constexpr int anchorWidth=9, anchorCount=145, patchWidth=4;
template<class T> __global__ void sample_anchors(Scene scene,const Tile *tiles,Transport *anchors) {
    Tile tile=tiles[blockIdx.x];
    for(int j=threadIdx.x;j<anchorCount;j+=blockDim.x) {
        int x,y;
        if(j<81) { x=4*(j%9); y=4*(j/9); }
        else { int k=j-81; x=4*(k%8)+2; y=4*(k/8)+2; }
        anchors[blockIdx.x*anchorCount+j]=solve_path<T>(scene,float(tile.x+x),float(tile.y+y));
    }
}
template<class T> DEV T group_sum(T x,unsigned mask) {
    return x+__shfl_xor_sync(mask,x,1)+__shfl_xor_sync(mask,x,2)+__shfl_xor_sync(mask,x,3);
}
template<class T> __global__ void render_tiles(Scene scene,const Tile *tiles,const Transport *anchors,
                                              V<float> *out,unsigned long long *counts) {
    constexpr int lanes=4; int tileIndex=blockIdx.x/64, patch=blockIdx.x%64;
    int localX=(patch%8)*patchWidth, localY=(patch/8)*patchWidth;
    Tile tile=tiles[tileIndex];
    int x0=tile.x+localX,y0=tile.y+localY;
    if(x0>=scene.width || y0>=scene.height) return;
    int pixel=threadIdx.x/lanes,lane=threadIdx.x%lanes; unsigned mask=0xfu<<((threadIdx.x%32)&~3);
    __shared__ Transport grid[25];
    bool coarse=false;
    Footprint footprint{};
    unsigned long long independent=0;
    if(anchors) {
        const Transport *corners=anchors+tileIndex*anchorCount;
        int k=(patch/8)*anchorWidth+patch%8;
        footprint={corners[k],corners[k+1],corners[k+anchorWidth],corners[k+anchorWidth+1]};
        coarse=footprint.agrees() && !footprint.a.critical &&
               transport_close(footprint.sample(.5f,.5f),corners[81+patch]);
        if(!coarse && threadIdx.x<25) {
            int i=threadIdx.x; grid[i]=solve_path<T>(scene,float(x0+i%5),float(y0+i/5));
            independent=1;
        }
    }
    __syncthreads(); int x=x0+pixel%4,y=y0+pixel/4;
    if(x>=scene.width || y>=scene.height) { if(independent) atomicAdd(counts+3,independent); return; }
    float u0=0,v0=0,uvScale=1; bool reuse=coarse;
    if(coarse) { uvScale=.25f; u0=(pixel%4)*uvScale; v0=(pixel/4)*uvScale; }
    else if(anchors) {
        int j=(pixel/4)*5+pixel%4;
        footprint={grid[j],grid[j+1],grid[j+5],grid[j+6]};
        int good=0;
        if(lane==0 && footprint.agrees()) {
            Transport center=solve_path<T>(scene,x+.5f,y+.5f);
            good=transport_close(footprint.sample(.5f,.5f),center);
            ++independent;
        }
        reuse=__shfl_sync(mask,good,0,lanes);
    }
    unsigned seed=hash(unsigned(y+scene.offsetY)*scene.canvasWidth+x+scene.offsetX);
    float jx=random01(seed),jy=random01(seed^0xadc83b19u);
    V<float> sum{};
    float sumY=0,sumY2=0;
    int previous=0,target=scene.sppMin,captured=0,escaped=0,unresolved=0,close=0,retried=0;
    while(true) {
        for(int q=previous+lane;q<target;q+=lanes) {
            float u=jx+.7548776662466927f*q,v=jy+.5698402909980532f*q;
            u-=floorf(u); v-=floorf(v);
            Transport ray;
            if(reuse) {
                ray=footprint.sample(u0+u*uvScale,v0+v*uvScale);
            } else {
                ray=solve_path<T>(scene,float(x)+u,float(y)+v); independent+=1+ray.retried; retried+=ray.retried;
            }
            V<float> rgb=shade(scene,ray); sum=sum+rgb;
            float Y=rgb.dot({.2126f,.7152f,.0722f});
            sumY+=Y; sumY2+=Y*Y;
            captured+=ray.end==-1; escaped+=ray.end==1;
            unresolved+=ray.end==0; close+=ray.critical;
        }
        if(target==scene.sppMax) break;
        float mean=group_sum(sumY,mask)/target, variance=hi(0.f,group_sum(sumY2,mask)/target-mean*mean);
        int cap=group_sum(captured,mask),esc=group_sum(escaped,mask); float error=sqrtf(variance/target);
        bool strong=group_sum(close,mask)>0;
        bool enough=!strong && !(cap>0 && esc>0) && error<.12f*fabsf(mean)+.004f;
        if(__shfl_sync(mask,int(enough),0,lanes)) break;
        previous=target;
        target=lo(scene.sppMax,target*2);
    }
    V<float> rgb{group_sum(sum.x,mask),group_sum(sum.y,mask),group_sum(sum.z,mask)};
    int bad=group_sum(unresolved,mask),critical=group_sum(close,mask);
    auto solved=group_sum(independent,mask); int doubleRetries=group_sum(retried,mask);
    if(lane==0) {
        out[tileIndex*1024+(localY+pixel/4)*32+localX+pixel%4]=rgb*(1.f/target);
        atomicAdd(counts,static_cast<unsigned long long>(target));
        if(bad) atomicAdd(counts+1,static_cast<unsigned long long>(bad));
        if(critical) atomicAdd(counts+2,1ull);
        if(solved) atomicAdd(counts+3,solved);
        if(doubleRetries) atomicAdd(counts+4,static_cast<unsigned long long>(doubleRetries));
    }
}
template<class Status> void check(Status result,const char *operation) {
    if(int(result)==0) return;
    if constexpr(std::is_same<Status,cudaError_t>::value)
        throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(result));
    else throw std::runtime_error(std::string(operation)+": cuFFT error "+std::to_string(result));
}
#define GPU(x) check((x),#x)
#define GPU_LAUNCH(...) do { __VA_ARGS__; GPU(cudaGetLastError()); } while(false)
template<class T> struct DeviceBuffer {
    T *data=nullptr;
    explicit DeviceBuffer(size_t n) { GPU(cudaMalloc(&data,n*sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&)=delete;
    void upload(const T *src,size_t n) { GPU(cudaMemcpy(data,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
    void download(T *dst,size_t n) { GPU(cudaMemcpy(dst,data,n*sizeof(T),cudaMemcpyDeviceToHost)); }
    void upload(const std::vector<T> &src) { upload(src.data(),src.size()); }
    void download(std::vector<T> &dst) { download(dst.data(),dst.size()); }
};
struct Texture {
    cudaArray_t pixels=nullptr;
    cudaTextureObject_t object=0;
    ~Texture() { if(object) cudaDestroyTextureObject(object); if(pixels) cudaFreeArray(pixels); }
    void upload(const void *raw,int w,int h) {
        if(!raw) return;
        cudaChannelFormatDesc channel=cudaCreateChannelDesc(16,16,16,16,cudaChannelFormatKindFloat);
        GPU(cudaMallocArray(&pixels,&channel,w,h));
        GPU(cudaMemcpy2DToArray(pixels,0,0,raw,size_t(w)*8,size_t(w)*8,h,cudaMemcpyHostToDevice));
        cudaResourceDesc resource{};
        resource.resType=cudaResourceTypeArray; resource.res.array.array=pixels;
        cudaTextureDesc text{};
        text.addressMode[0]=cudaAddressModeWrap; text.addressMode[1]=cudaAddressModeClamp;
        text.filterMode=cudaFilterModePoint; text.readMode=cudaReadModeElementType; text.normalizedCoords=1;
        GPU(cudaCreateTextureObject(&object,&resource,&text,nullptr));
    }
};
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
struct Crop { int x,y,width,height; };
enum Counter { samples, unresolved, criticalPixels, geodesics, retried, counterCount };
struct RenderReport { double seconds,peakMiB; std::array<unsigned long long,counterCount> counters; };
struct WorkerResult { RenderReport report{}; std::exception_ptr failure; };
double allocation_mib(size_t start,size_t current) { return double(start>current?start-current:0)/1048576.; }
RenderReport render(const Settings &settings,const int *devices,int nDevices,
                    const void *sky,int sw,int sh,float *image,bool verbose,Crop crop={}) {
    std::vector<float> temperature;
    std::vector<V<float>> spectrum;
    Scene base=prepare(settings,temperature,spectrum);
    base.skyW=sw; base.skyH=sh;
    base.canvasWidth=settings.width; base.canvasHeight=settings.height;
    if(crop.width>0) {
        base.width=crop.width; base.height=crop.height;
        base.offsetX=crop.x; base.offsetY=crop.y;
    }
    std::vector<Tile> tiles;
    for(int y=0;y<base.height;y+=32) for(int x=0;x<base.width;x+=32) tiles.push_back({x,y});
    std::sort(tiles.begin(),tiles.end(),[](Tile a,Tile b) {
        return hash(unsigned(a.x/32)*0x9e3779b9u+unsigned(a.y/32))<
               hash(unsigned(b.x/32)*0x9e3779b9u+unsigned(b.y/32));
    });
    size_t total=tiles.size(); constexpr size_t chunk=64;
    std::atomic<size_t> next{0},finished{0};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false},failed{false};
    std::vector<std::thread> workers;
    std::vector<WorkerResult> results(nDevices);
    auto start=Clock::now();
    for(int worker=0;worker<nDevices;++worker) workers.emplace_back([&,worker] {
        int dev=devices[worker]; auto &[report,failure]=results[worker];
        try {
            GPU(cudaSetDevice(dev)); size_t avail,capacity;
            GPU(cudaMemGetInfo(&avail,&capacity)); const size_t textureBytes=size_t(sw)*sh*8;
            if(textureBytes+128*1024*1024>avail)
                throw std::runtime_error("GPU "+std::to_string(dev)+" has insufficient free VRAM for the sky texture");
            Texture texture;
            texture.upload(sky,sw,sh);
            DeviceBuffer<float> dTemp(temperature.size());
            DeviceBuffer<V<float>> dSpectrum(spectrum.size()),dColors(chunk*1024);
            DeviceBuffer<Tile> dTiles(chunk);
            DeviceBuffer<unsigned long long> dCounts(counterCount);
            const bool reuse=!settings.exactSubrays && settings.sppMax>1;
            DeviceBuffer<Transport> anchors(reuse?chunk*anchorCount:1);
            dTemp.upload(temperature); dSpectrum.upload(spectrum);
            GPU(cudaMemset(dCounts.data,0,5*sizeof(unsigned long long)));
            Scene scene=base; scene.sky=texture.object;
            scene.temperatures=dTemp.data; scene.spectra=dSpectrum.data;
            std::vector<V<float>> colors(chunk*1024);
            size_t currentAvail; GPU(cudaMemGetInfo(&currentAvail,&capacity));
            report.peakMiB=allocation_mib(avail,currentAvail);
            if(verbose) fprintf(stderr,"GPU %d: %.0f MiB free at start, %.0f MiB allocation delta\n",
                                dev,double(avail)/1048576.,report.peakMiB);
            ++ready;
            while(!go && !failed) std::this_thread::yield();
            while(!failed) {
                size_t first=next.fetch_add(chunk);
                if(first>=total) break;
                size_t n=std::min(chunk,total-first); dTiles.upload(tiles.data()+first,n);
                Transport *grid=reuse?anchors.data:nullptr;
                auto launch=[&](auto precision) {
                    using T=decltype(precision);
                    if(grid) GPU_LAUNCH(sample_anchors<T><<<n,128>>>(scene,dTiles.data,grid));
                    GPU_LAUNCH(render_tiles<T><<<64*n,64>>>(scene,dTiles.data,grid,dColors.data,dCounts.data));
                };
                if(scene.precision==2) launch(0.); else launch(0.f);
                if(reuse) report.counters[geodesics]+=n*anchorCount;
                dColors.download(colors.data(),1024*n);
                for(size_t b=0;b<n;++b) {
                    Tile t=tiles[first+b];
                    for(int y=0;y<std::min(32,base.height-t.y);++y)
                        std::copy_n(colors.data()+b*1024+y*32,std::min(32,base.width-t.x),
                            reinterpret_cast<V<float>*>(image)+size_t(t.y+y)*base.width+t.x);
                }
                size_t done=finished.fetch_add(n)+n;
                if(verbose && (done==total || done/(chunk*8)!=(done-n)/(chunk*8)))
                    fprintf(stderr,"%zu/%zu tiles (%.1f%%), %.1fs\n",done,total,100.*done/total,seconds(start));
            }
            auto anchorRays=report.counters[geodesics];
            dCounts.download(report.counters.data(),counterCount);
            GPU(cudaMemGetInfo(&currentAvail,&capacity));
            report.peakMiB=std::max(report.peakMiB,allocation_mib(avail,currentAvail));
            report.counters[geodesics]+=anchorRays;
        } catch(...) { failure=std::current_exception(); failed=true; }
    });
    while(ready<nDevices && !failed) std::this_thread::yield();
    start=Clock::now();
    go=true;
    for(auto &worker:workers) worker.join();
    RenderReport totalReport{seconds(start),0,{}};
    for(const auto &[report,failure]:results) {
        if(failure) std::rethrow_exception(failure);
        for(int i=0;i<counterCount;++i) totalReport.counters[i]+=report.counters[i];
        totalReport.peakMiB=std::max(totalReport.peakMiB,report.peakMiB);
    }
    return totalReport;
}
struct Probe { double x,y; };
template<class T,bool Tight>
__global__ void probe_rays(Scene s,const Probe *in,Ray<double> *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        auto ray=trace<T,true,Tight>(s,T(in[i].x),T(in[i].y));
        out[i]={static_cast<const Transport&>(ray),double(ray.nearest),double(ray.error),double(ray.worstRadius)};
    }
}
std::vector<Ray<double>> probe(const Settings &s,const std::vector<Probe> &probes,bool tight=true) {
    Scene scene=scene_geometry(s);
    DeviceBuffer<Probe> input(probes.size());
    DeviceBuffer<Ray<double>> output(probes.size());
    input.upload(probes);
    dim3 grid((probes.size()+127)/128);
    if(tight) GPU_LAUNCH(probe_rays<double,true><<<grid,128>>>(scene,input.data,output.data,probes.size()));
    else if(s.precision==2)
        GPU_LAUNCH(probe_rays<double,false><<<grid,128>>>(scene,input.data,output.data,probes.size()));
    else GPU_LAUNCH(probe_rays<float,false><<<grid,128>>>(scene,input.data,output.data,probes.size()));
    std::vector<Ray<double>> rays(probes.size());
    output.download(rays); return rays;
}
bool physics_tests(Settings s,int device) {
    GPU(cudaSetDevice(device));
    s.cameraR=45; s.inclination=81.5; s.azimuth=s.roll=0;
    s.beta[0]=s.beta[1]=s.beta[2]=0; s.spin=.94; s.eps=.001; s.escape=150;
    std::vector<Probe> samples;
    for(unsigned j=0;j<40000;++j) {
        double p=2*pi*hash(2*j+827)/4294967296., b=8*sqrt(hash(2*j+25)/4294967296.)/s.cameraR;
        samples.push_back({b*cos(p),b*sin(p)});
    }
    auto rays=probe(s,samples,false); double error=0,worstRadius=0; int count=0;
    for(auto ray:rays) if(ray.nearest<3.5) {
        if(ray.error>error) { error=ray.error; worstRadius=ray.worstRadius; }
        if(ray.end!=0) ++count;
        if(count==10000) break;
    }
    bool conservation=count==10000 && error<1e-5;
    printf("Hamiltonian |H|/p_t^2: %d rays, max %.8g at r=%.5f M [%s]\n",count,error,worstRadius,conservation?"PASS":"FAIL");
    s.spin=0; s.cameraR=500; s.inclination=90; s.escape=1000;
    double exact=asin(sqrt(27.)*sqrt(1-2/s.cameraR)/s.cameraR);
    double far=asin(sqrt(27.)/s.cameraR), low=exact*.985,high=exact*1.015;
    const size_t num=1025; samples.resize(num);
    for(size_t j=0;j<num;++j) samples[j]={tan(low+(high-low)*j/(num-1)),0};
    rays=probe(s,samples); size_t at=0;
    while(at<num && rays[at].end==-1) ++at;
    double measured=low+(high-low)*(double(at)-.5)/(num-1);
    double relative=abs(measured/exact-1), asymptotic=abs(measured/far-1);
    double b=sin(measured)*s.cameraR/sqrt(1-2/s.cameraR);
    bool angular=at>0 && at<num && rays[at].end==1 && relative<.002 && abs(b/sqrt(27.)-1)<.002;
    printf("Schwarzschild: measured %.10f rad, finite-distance %.10f, error %.6f%%, "
           "asymptotic deviation %.6f%%, b/M %.8f [%s]\n",
           measured,exact,100*relative,100*asymptotic,b,angular?"PASS":"FAIL");
    s.spin=.99; double a=s.spin, rObs=s.cameraR;
    Camera camera=make_camera(s);
    Metric<double> m(camera.x,a);
    Four<double> axial{0,{-camera.x.y,camera.x.x,0}};
    double axialNorm=sqrt(m.dot(axial,axial));
    auto critical=[&](double r) {
        double xi=(r*r*(r-3)+a*a*(r+1))/(a*(1-r)), eta=r*r*r*(4*a*a-r*(r-3)*(r-3))/(a*a*(r-1)*(r-1));
        double obs=camera.u.t-camera.u.v.y/camera.x.x*xi;
        double x=-xi/axialNorm,y=sqrt(std::max(eta,0.))/rObs, radial=sqrt(obs*obs-x*x-y*y);
        return Probe{x/radial,y/radial};
    };
    double pro=2*(1+cos(2./3*acos(-a))),retro=2*(1+cos(2./3*acos(a)));
    Probe left=critical(pro),right=critical(retro);
    constexpr double delta=2.5e-6; samples.clear();
    for(int side:{-1,1}) for(double f:{0.,.018,.045}) {
        auto edge=critical(side==-1?pro+(retro-pro)*f:retro-(retro-pro)*f);
        samples.push_back({edge.x-side*delta,edge.y}); samples.push_back({edge.x+side*delta,edge.y});
    }
    rays=probe(s,samples); bool agrees=true;
    for(size_t j=0;j<rays.size();j+=2) {
        bool bracket=rays[j].end==-1 && rays[j+1].end==1;
        if(!bracket) printf("  edge (%g,%g): termination %d / %d, r_min %.8f / %.8f\n",
                            samples[j].x,samples[j].y,rays[j].end,rays[j+1].end, rays[j].nearest,rays[j+1].nearest);
        agrees&=bracket;
    }
    double mid=(left.x+right.x)*rObs/2; double roundingLeft=critical(pro+(retro-pro)*.045).x-left.x;
    double roundingRight=right.x-critical(retro-(retro-pro)*.045).x;
    bool dShape=mid>1.8 && mid<2.5 && roundingLeft>0 && roundingLeft<roundingRight;
    bool orbits=abs(isco(.99)-1.4545)<.0001 && abs(isco(-.99)-8.9719)<.0001;
    printf("Kerr a=.99: shadow midpoint %.6f M, edge brackets %s, D shape %s, ISCO %.7f / %.7f [%s]\n",
           mid,agrees?"match":"mismatch",dShape?"yes":"no",isco(.99),isco(-.99),
           agrees&&dShape&&orbits?"PASS":"FAIL");
    fflush(stdout); return conservation && angular && agrees && dShape && orbits;
}
struct FFT {
    cufftHandle handle=0;
    ~FFT() { if(handle) cufftDestroy(handle); }
    FFT(int h,int w,cufftType type) { GPU(cufftPlan2d(&handle,h,w,type)); }
};
__global__ void pupil(cufftComplex *out,int n,int shape) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n*n) return;
    float x=p%n-n*.5f+.5f,y=p/n-n*.5f+.5f, r=hypotf(x,y), R=64; bool open=r<R;
    if(shape==2) open=fabsf(y)<.8660254f*R && .8660254f*fabsf(x)+.5f*fabsf(y)<.8660254f*R;
    if(shape==3) open=open && r>.25f*R && fabsf(x)>1 && fabsf(y)>1;
    out[p]={open?1.f:0.f,0.f};
}
__global__ void spectrum_product(cufftComplex *image,const cufftComplex *filter,size_t n) {
    size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(p<n) {
        auto a=image[p],b=filter[p];
        image[p]={a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};
    }
}
__global__ void pad_channel(const V<float> *image,float *plane,int w,int h,int nx,int ny,int ch) {
    size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=size_t(nx)*ny) return;
    int x=j%nx,y=j/nx; x=x<w?x:x>=nx-80?0:w-1;
    y=y<h?y:y>=ny-80?0:h-1; V<float> c=image[size_t(y)*w+x]; plane[j]=ch==0?c.x:ch==1?c.y:c.z;
}
__global__ void mix_channel(V<float> *image,const float *plane,int w,int h,int nx,int ch,float mix,float norm) {
    size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=size_t(w)*h) return;
    V<float> c=image[j]; float *q=ch==0?&c.x:ch==1?&c.y:&c.z; *q=lerp(*q,plane[(j/w)*nx+j%w]*norm,mix);
    image[j]=c;
}
double optics(const Settings &s,int device,float *raw) {
    if(s.aperture==0 || s.psf==0) return 0;
    GPU(cudaSetDevice(device));
    size_t available,capacity,current; GPU(cudaMemGetInfo(&available,&capacity)); constexpr int grid=512,radius=80;
    std::vector<cufftComplex> transform(grid*grid);
    {
        DeviceBuffer<cufftComplex> z(transform.size());
        FFT fft(grid,grid,CUFFT_C2C);
        GPU_LAUNCH(pupil<<<grid*grid/256,256>>>(z.data,grid,s.aperture));
        GPU(cufftExecC2C(fft.handle,z.data,z.data,CUFFT_FORWARD));
        z.download(transform);
    }
    int w=s.width,h=s.height,nx=(w+2*radius+255)/256*256,ny=(h+2*radius+255)/256*256;
    size_t area=size_t(nx)*ny,frequency=size_t(nx/2+1)*ny,sz=size_t(w)*h;
    std::vector<float> kernel(area);
    double norm=0;
    for(int y=-radius;y<=radius;++y) for(int x=-radius;x<=radius;++x) {
        auto a=transform[((y+grid)%grid)*grid+(x+grid)%grid]; float v=a.x*a.x+a.y*a.y;
        kernel[size_t((y+ny)%ny)*nx+(x+nx)%nx]=v; norm+=v;
    }
    for(float &v:kernel) v/=norm;
    DeviceBuffer<V<float>> image(sz);
    DeviceBuffer<float> plane(area);
    DeviceBuffer<cufftComplex> filter(frequency),data(frequency);
    FFT forward(ny,nx,CUFFT_R2C),backward(ny,nx,CUFFT_C2R);
    plane.upload(kernel); image.upload(reinterpret_cast<const V<float>*>(raw),sz);
    GPU(cufftExecR2C(forward.handle,plane.data,filter.data));
    for(int ch=0;ch<3;++ch) {
        GPU_LAUNCH(pad_channel<<<(area+255)/256,256>>>(image.data,plane.data,w,h,nx,ny,ch));
        GPU(cufftExecR2C(forward.handle,plane.data,data.data));
        GPU_LAUNCH(spectrum_product<<<(frequency+255)/256,256>>>(data.data,filter.data,frequency));
        GPU(cufftExecC2R(backward.handle,data.data,plane.data));
        GPU_LAUNCH(mix_channel<<<(sz+255)/256,256>>>(image.data,plane.data,w,h,nx,ch,s.psf,1.f/area));
    }
    image.download(reinterpret_cast<V<float>*>(raw),sz); GPU(cudaMemGetInfo(&current,&capacity));
    return allocation_mib(available,current);
}
template<class F> int guarded(F work) {
    try { return work(); }
    catch(const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}
extern "C" int kerr_render(const Settings *s,const int *devices,int nDevices,const void *sky,
                           int sw,int sh,float *image,RenderReport *report,int verbose) {
    return guarded([&] { *report=render(*s,devices,nDevices,sky,sw,sh,image,verbose); return 0; });
}
extern "C" int kerr_render_crop(const Settings *s,const int *devices,int nDevices,
                                const void *sky,int sw,int sh,float *image,RenderReport *report,
                                int x,int y,int width,int height) {
    return guarded([&] {
        if(x<0 || y<0 || width<1 || height<1 || x+width>s->width || y+height>s->height)
            throw std::runtime_error("crop outside the native canvas");
        *report=render(*s,devices,nDevices,sky,sw,sh,image,false,{x,y,width,height});
        return 0;
    });
}
extern "C" int kerr_physics(const Settings *s,int device) {
    return guarded([&] { return !physics_tests(*s,device); });
}
extern "C" int kerr_optics(const Settings *s,int device,float *image,double *peak) {
    return guarded([&] { *peak=optics(*s,device,image); return 0; });
}
extern "C" size_t kerr_settings_size() { return sizeof(Settings); }
extern "C" int kerr_benchmark(const Settings *defaults,const int *devices) {
    return guarded([&] {
        Settings s=*defaults;
        s.width=3840; s.height=2160; s.sppMin=s.sppMax=1;
        s.opening=0; s.skyScale=0; s.turbulence=.3; s.octaves=3;
        size_t n=size_t(s.width)*s.height*3;
        std::vector<float> one(n),two(n);
        auto single=render(s,devices,1,nullptr,0,0,one.data(),false);
        auto dual=render(s,devices,2,nullptr,0,0,two.data(),false); double square=0;
        for(size_t j=0;j<n;++j) { double d=one[j]-two[j]; square+=d*d; }
        double rms=sqrt(square/n), ratio=dual.seconds/single.seconds;
        bool ok=rms==0 && ratio<=.55 && !single.counters[unresolved] && !dual.counters[unresolved];
        printf("4K CUDA benchmark: one GPU %.3fs, two GPUs %.3fs, ratio %.2f%%, "
               "RGB RMSE %.9g [%s]\n",single.seconds,dual.seconds,100*ratio,rms,ok?"PASS":"FAIL");
        fflush(stdout); return !ok;
    });
}
