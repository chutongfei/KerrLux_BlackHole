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
#include "kerrlux_certified.hpp"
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
    T t{}; V<T> v{};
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
    T r,r2,rInv,inv,q,den,invDen,f,a; V<T> l;
    HD Metric(V<T> x,T spin):a(spin) {
        T a2=a*a, az=a*x.z; q=x.dot(x)-a2; den=hi(T(1e-12),positive_sqrt(q*q+T(4)*az*az));
        r2=hi(T(1e-12),T(0.5)*(q+den)); rInv=inverse<true>(r2); r=r2*rInv;
        inv=inverse(r2+a2); invDen=inverse(den); f=T(2)*r*invDen; l={(r*x.x-a*x.y)*inv,(r*x.y+a*x.x)*inv,x.z*rInv};
    }
    HD T null_dot(Four<T> u) const { return l.dot(u.v)-u.t; }
    HD T dot(Four<T> u,Four<T> v) const { return u.flat(v)+f*null_dot(u)*null_dot(v); }
    HD Four<T> lower(Four<T> u) const { T s=f*null_dot(u); return {-u.t-s,u.v+l*s}; }
    HD T ham(State<T> y,T pt) const { T L=pt+l.dot(y.p); return T(0.5)*(y.p.dot(y.p)-pt*pt-f*L*L); }
    HD State<T> deriv(State<T> y,T pt,T &cOut) const {
        T L=pt+l.dot(y.p), a2=a*a, g=l.z, c=L*f; cOut=c;
        V<T> dr{r*y.x.x*invDen,r*y.x.y*invDen,(r2+a2)*g*invDen};
        V<T> dL{(r*y.p.x+a*y.p.y)*inv,(r*y.p.y-a*y.p.x)*inv,y.p.z*rInv}; T dLdr=-l.dot(dL), halfGradF=rInv*(T(0.5)-q*invDen);
        V<T> dp=dL*c+dr*(c*(dLdr+L*halfGradF)); dp.z-=c*L*a2*g*rInv*invDen;
        return {y.p-l*c,dp};
    }
};
template<class T> HD State<T> rk4_step(State<T> y,const Metric<T> &m1,T pt,T a,T h,T &dt) {
    T c1,c2,c3,c4, h6=h*T(1./6.); State<T> k1=m1.deriv(y,pt,c1), v=y+k1*(h*T(0.5));
    State<T> k2=Metric<T>(v.x,a).deriv(v,pt,c2); v=y+k2*(h*T(0.5));
    State<T> k3=Metric<T>(v.x,a).deriv(v,pt,c3); v=y+k3*h; State<T> k4=Metric<T>(v.x,a).deriv(v,pt,c4);
    dt=-h*pt-h6*(c1+T(2)*(c2+c3)+c4);
    return (k1+(k2+k3)*T(2)+k4)*h6;
}
DEV __noinline__ State<double> precise_increment(State<double> s,double pt,double a,double h,double &dt) { return rk4_step(s,Metric<double>(s.x,a),pt,a,h,dt); }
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
    double i=s.inclination*pi/180, p=s.azimuth*pi/180, r=s.cameraR, a=s.spin; double R=hypot(r,a), st=sin(i), ct=cos(i), cp=cos(p), sp=sin(p);
    V<double> x{R*st*cp,R*st*sp,r*ct}; Metric<double> m(x,a); double om=2*a*r/(pow(r*r+a*a,2)-a*a*(r*r-2*r+a*a)*st*st);
    Four<double> u{1,{-om*x.y,om*x.x,0}}; u=u*(1/sqrt(-m.dot(u,u)));
    Four<double> axes[]={{0,{-sp,cp,0}}, {0,{r/R*st*cp,r/R*st*sp,ct}}, {0,{R*ct*cp,R*ct*sp,-r*st}}};
    for(int k=0;k<3;++k) {
        auto proj=axes[k]+u*m.dot(axes[k],u), basis=proj;
        for(int j=0;j<k;++j) basis=basis-axes[j]*m.dot(proj,axes[j]);
        axes[k]=basis*(1/sqrt(m.dot(basis,basis)));
    }
    auto &phi=axes[0], &rad=axes[1], &theta=axes[2];
    double b2=s.beta[0]*s.beta[0]+s.beta[1]*s.beta[1]+s.beta[2]*s.beta[2], gamma=1/sqrt(1-b2);
    auto b=rad*s.beta[0]+theta*s.beta[1]+phi*s.beta[2], boost=u*gamma+b*(gamma*gamma/(1+gamma));
    for(int k=0;k<3;++k) axes[k]=axes[k]+boost*s.beta[(k+2)%3];
    double c=cos(s.roll*pi/180), sn=sin(s.roll*pi/180);
    return {x,(u+b)*gamma,rad,phi*c-theta*sn,phi*(-sn)-theta*c,tan(s.fov*pi/360)};
}
template<class T> HD State<T> launch(const Camera &c,T a,T x,T y,T &pt) {
    T norm=T(1)/sqrt(T(1)+x*x+y*y); Four<double> k=c.u+(c.radial-c.right*double(x)-c.up*double(y))*double(norm);
    auto cov=Metric<double>(c.x,double(a)).lower(k); pt=T(cov.t);
    return {c.x.as<T>(),cov.v.as<T>()};
}
double isco(double a) {
    double z1=1+cbrt(1-a*a)*(cbrt(1+a)+cbrt(1-a)), z2=sqrt(3*a*a+z1*z1);
    return 3+z2-copysign(sqrt(hi(0.,(3-z1)*(3+z1+2*z2))),a);
}
double flux(double r,double a,double edge) {
    if(r<=edge) return 0;
    double x=sqrt(r), x0=sqrt(edge), q=acos(a)/3, roots[]{2*cos(q-pi/3),2*cos(q+pi/3),-2*cos(q)};
    double d=x-x0, integral=d-1.5*a*log1p(d/x0); for(double t:roots) integral-=t*(t*t-1)/4*log1p(d/(x0-t));
    return hi(0.,1.5*integral/(r*r*(x*x*x-3*x+2*a)));
}
constexpr int tableSize=4096; constexpr double spectrumLow=500., spectrumHigh=2.e5;
struct FlowNode { float rho,chi,tau,ur; };
struct Photon { double energy,angular,carter; };
struct Scene {
    Camera cam; double a,rh,stop,escape,panX,panY; float stable,inner,outer,opening,flare,tau,slope,plunge,winding,turbulence;
    float beam,shift,hotR,hotAngle,hotWidth,hotBoost,starScale;
    float gasB,gasEll,gasK,flowBlend,flowEnd,flowDensity,tempRef,verticalCool,nirMix,tempFalloff,skyMatrix[9];
    V<float> extinction; float coreH,radialScale,zonalStrength,chromosphere,windBound;
    float starDensity,starDiversity,galacticBand,targetSigma,targetFlux,targetKelvin;
    V<float> targetAxis,targetRight,targetUp; int targetType,canvasWidth,canvasHeight,offsetX,offsetY;
    int sense,octaves,hotspot,width,height,sppMin,sppMax,skyW,skyH,precision;
    cudaTextureObject_t sky; const float *temperatures; const V<float> *spectra; const FlowNode *flow;
};
double gaussian(double l,double m,double left,double right) { double x=(l-m)*(l<m?left:right); return exp(-x*x/2); }
V<double> cie(double l) {
    auto g=[&](double m,double a,double b) { return gaussian(l,m,a,b); };
    return {1.056*g(599.8,.0264,.0323)+.362*g(442,.0624,.0374)-.065*g(501.1,.049,.0382),
            .821*g(568.8,.0213,.0247)+.286*g(530.9,.0613,.0322), 1.217*g(437,.0845,.0278)+.681*g(459,.0385,.0725)};
}
V<double> planck(double t) {
    constexpr double nodes[]{0.,.269543155952345,.519096129206812,.730152005574049,.887062599768095,.978228658146057};
    constexpr double weights[]{.272925086777901,.262804544510247,.233193764591990,.186290210927734,.125580369464905,.055668567116174};
    V<double> xyz{};
    for(int j=-5;j<=5;++j) {
        int k=abs(j); double l=580+copysign(200*nodes[k],double(j)), b=pow(550/l,5)/expm1(1.438776877e7/(l*t)); xyz=xyz+cie(l)*(b*weights[k]);
    }
    return xyz;
}
V<double> linear_rgb(V<double> xyz) { return {3.2406*xyz.x-1.5372*xyz.y-.4986*xyz.z,-.9689*xyz.x+1.8758*xyz.y+.0415*xyz.z,.0557*xyz.x-.2040*xyz.y+1.0570*xyz.z}; }
Scene scene_geometry(const Settings &s) { Scene d{}; d.cam=make_camera(s); d.a=s.spin; d.rh=1+sqrt(1-d.a*d.a); d.stop=d.rh+s.eps;
    d.escape=s.escape; d.precision=s.precision; return d;
}
Scene prepare(const Settings &s,std::vector<float> &temperature,std::vector<V<float>> &spectrum,std::vector<FlowNode> &flowTab) {
    Scene d=scene_geometry(s); d.stable=isco(s.spin*s.orbit);
    d.inner=s.rin>0?hi(s.rin,d.stop):s.plunge>0?d.stop:double(d.stable); d.outer=s.rout;
    d.coreH=s.coreH; d.radialScale=s.radialScale; d.zonalStrength=s.zonalStrength;
    d.chromosphere=s.coreH>0?s.chromosphere:0; d.panX=s.pan[0]; d.panY=s.pan[1]; d.opening=s.coreH>0?s.windH:s.opening; d.flare=s.flare;
    d.windBound=d.opening*hi(pow(d.outer/10.,s.flare-1),pow(d.stop/10.,s.flare-1));
    d.tau=s.tau; d.slope=s.slope; d.plunge=s.plunge; d.winding=s.winding; d.turbulence=s.turbulence;
    d.beam=s.beam; d.shift=s.shift; d.hotR=s.hot[0]; d.hotAngle=s.hot[1]*pi/180; d.hotWidth=s.hot[2]; d.hotBoost=s.boost;
    d.starScale=s.skyScale; d.sense=s.orbit; d.octaves=s.octaves; d.hotspot=s.hotspot;
    d.width=s.width; d.height=s.height; d.sppMin=s.sppMin; d.sppMax=s.sppMax;
    d.verticalCool=s.verticalCool; d.nirMix=s.nirMix; d.tempFalloff=s.tempFalloff;
    d.extinction={1.f,float(pow(630./532.,s.extinctionSlope)),float(pow(630./455.,s.extinctionSlope))};
    d.starDensity=s.starDensity; d.starDiversity=s.starDiversity; d.galacticBand=s.galacticBand;
    d.targetType=s.targetType; d.targetFlux=s.targetFlux; d.targetKelvin=s.targetKelvin; d.targetSigma=s.targetRadius*pi/180;
    auto axis=d.cam.x.unit()*(-1.); double azCam=s.azimuth*pi/180;
    V<double> right{-sin(azCam),cos(azCam),0}; right=(right-axis*axis.dot(right)).unit();
    V<double> up{axis.y*right.z-axis.z*right.y,axis.z*right.x-axis.x*right.z,axis.x*right.y-axis.y*right.x}; up=up*(-1.);
    d.targetAxis=(axis+right*tan(s.targetOffset[0]*pi/180)+up*tan(s.targetOffset[1]*pi/180)).unit().as<float>();
    d.targetRight=right.as<float>(); d.targetUp=up.as<float>();
    double aEff=s.spin*s.orbit, rI=isco(aEff), xI=sqrt(rI), gap=rI-d.rh, dr=(d.outer-d.stop)/(tableSize-1);
    double ell=(rI*rI-2*aEff*xI+aEff*aEff)/(xI*xI*xI-2*xI+aEff), edge=hi(double(d.inner),rI);
    auto gas=kerrlux::make_sonic_model(aEff,ell,rI-.15*gap);
    auto outerGas=kerrlux::eval_sonic_point(gas,rI+.35*gap), iscoGas=kerrlux::eval_sonic_point(gas,rI);
    if(!gas.valid || !outerGas.certified || !iscoGas.certified) throw std::runtime_error("Sonic flow failed to bracket the ISCO");
    d.gasB=sqrt(gas.B2); d.gasEll=ell*s.orbit; d.gasK=gas.K; d.flowBlend=rI+.17*gap; d.flowEnd=rI+.35*gap; d.flowDensity=iscoGas.rho;
    auto returning=s.returningRad>0 && s.tau>0?
        kerrlux::solve_killing_returning_operator(aEff,edge,d.outer,s.returningRad,16,12,36,flux):kerrlux::ReturningSolution{};
    if(s.returningRad>0 && s.tau>0 && !returning.certified) throw std::runtime_error("Returning-radiation contraction failed");
    temperature.resize(tableSize); flowTab.resize(tableSize); std::vector<double> reprocessed;
    if(returning.certified) for(size_t i=0;i<returning.rGrid.size();++i)
        reprocessed.push_back(hi(0.,returning.surfaceFlux[i]-flux(returning.rGrid[i],aEff,edge)));
    double anchorFlux=flux(d.flowEnd,aEff,edge), peak=0, chi=0,tau=0, prevChi=0,prevTau=0;
    for(int j=tableSize-1;j>=0;--j) {
        double r=d.stop+j*dr, x=sqrt(r), delta=(r-d.rh)*(r-(2-d.rh)), r2=r*r, a2=aEff*aEff;
        auto flow=r<=d.flowEnd?kerrlux::eval_sonic_point(gas,r):outerGas;
        if(!flow.certified) throw std::runtime_error("Uncertified sonic flow at radius "+std::to_string(r));
        double rho=flow.rho*pow(lo(1.,double(d.flowEnd)/r),.5), ur=-sqrt(gas.J2)/(r*rho);
        double z=clamp((r-d.flowBlend)/(d.flowEnd-d.flowBlend),0.,1.), blend=z*z*z*(10+z*(6*z-15));
        double om=1/(r*x+aEff), absU=sqrt(1+r2*ur*ur/delta), ut=0, up=0;
        if(blend>0) { ut=absU*(r*x+aEff)/(pow(r,.75)*sqrt(x*x*x-3*x+2*aEff)); up=ut*om; }
        if(blend<1) {
            double em=d.gasB/(1+gas.K*cbrt(rho)), bm=(ell-aEff)*em, p=(r2+a2-aEff*ell)*em; ut=blend*ut+(1-blend)*((r2+a2)*p/delta+aEff*bm)/r2;
            up=blend*up+(1-blend)*(aEff*p/delta+bm)/r2;
        }
        double cd=s.orbit*(up/ur-2*aEff*r/((r2+a2)*delta)), td=ut/ur-2*r/delta;
        if(j<tableSize-1) { chi-=.5*dr*(cd+prevChi); tau-=.5*dr*(td+prevTau); }
        prevChi=cd; prevTau=td; flowTab[j]={float(rho),float(chi),float(tau),float(ur)};
        double seed=flux(r,aEff,edge), heat=blend*seed+(1-blend)*anchorFlux*pow(rho/outerGas.rho,4./3.);
        if(!reprocessed.empty() && r>=edge) {
            const auto &f=reprocessed;
            double q=clamp(log(r/edge)/log(d.outer/edge),0.,1.)*(f.size()-1); int k=lo(int(q),int(f.size())-2);
            heat+=f[k]+(f[k+1]-f[k])*(q-k);
        }
        temperature[j]=pow(hi(0.,heat),.25); peak=hi(peak,double(temperature[j]));
    }
    auto ref=flowTab[std::clamp(int((rI-d.stop)/dr),0,tableSize-1)];
    for(auto &f:flowTab) { f.chi-=ref.chi; f.tau-=ref.tau; }
    constexpr double G=6.67430e-11,c=299792458.,sun=1.98847e30,mp=1.67262192369e-27,sigT=6.6524587321e-29,sigSB=5.670374419e-8;
    double mass=s.mass*sun, rg=G*mass/(c*c), mdot=s.edd*4*pi*G*mass*mp/(0.1*c*sigT);
    double scale=s.physical?pow(mdot*c*c/(4*pi*rg*rg*sigSB),.25):s.tempPeak/hi(1e-12,peak);
    d.tempRef=peak*scale; for(auto &t:temperature) t*=scale;
    const V<double> lum{.2126,.7152,.0722}; auto white=linear_rgb(planck(s.whiteBalance)); white=white*(1/white.dot(lum));
    spectrum.resize(2*tableSize); const double norm=planck(s.coreH>0?2300.:2850.).y;
    for(int j=0;j<tableSize;++j) {
        double t=spectrumLow*pow(spectrumHigh/spectrumLow,double(j)/(tableSize-1)); auto rgb=linear_rgb(planck(t));
        spectrum[tableSize+j]={float(hi(0.,rgb.x/norm)),float(hi(0.,rgb.y/norm)),float(hi(0.,rgb.z/norm))};
        rgb={hi(0.,rgb.x/white.x),hi(0.,rgb.y/white.y),hi(0.,rgb.z/white.z)}; spectrum[j]=(rgb*(1/hi(1e-20,rgb.dot(lum)))).as<float>();
    }
    double az=s.skyEuler[2]*pi/180, ay=s.skyEuler[1]*pi/180, ax=s.skyEuler[0]*pi/180;
    double cz=cos(az),sz=sin(az),cy=cos(ay),sy=sin(ay),cx=cos(ax),sx=sin(ax);
    double rot[]{cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,-sy,cy*sx,cy*cx};
    for(int j=0;j<9;++j) d.skyMatrix[j]=float(rot[j]); return d;
}
HD unsigned hash(unsigned x) { x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16); }
DEV float random01(unsigned seed) { return (hash(seed)>>8)*0x1p-24f; }
DEV float smooth(float t) { return t*t*t*(t*(t*6-15)+10); }
DEV float lerp(float a,float b,float t) { return fmaf(t,b-a,a); }
template<int BasePeriod=0> DEV float noise(float x,float y,float z,int octave=0) {
    int period=BasePeriod<<octave, ix=int(floorf(x)),iy=int(floorf(y)),iz=int(floorf(z)); x-=ix; y-=iy; z-=iz; float f[8];
    for(int v=0;v<8;++v) {
        int dx=v&1,dy=(v>>1)&1,dz=v>>2, row=iy+dy; if(period) row&=period-1;
        unsigned h=hash(unsigned(ix+dx)*0x9e3779b9u^unsigned(row)*0x85ebca6bu^unsigned(iz+dz)*0xc2b2ae35u);
        float gx=x-dx,gy=y-dy,gz=z-dz, u=(h&8)?gy:gx, w=(h&8)?gz:((h&4)?gz:gy); f[v]=((h&1)?-u:u)+((h&2)?-w:w);
    }
    float tx=smooth(x),ty=smooth(y),tz=smooth(z);
    return lerp(lerp(lerp(f[0],f[1],tx),lerp(f[2],f[3],tx),ty),lerp(lerp(f[4],f[5],tx),lerp(f[6],f[7],tx),ty),tz);
}
DEV float omega(float r,const Scene &s) { return s.sense/(r*sqrtf(r)+s.sense*float(s.a)); }
DEV float height(float r,const Scene &s) { return s.opening*r*powf(r/10.f,s.flare-1.f); }
DEV float circular_blend(float r,const Scene &s) { return smooth(clamp((r-s.flowBlend)/(s.flowEnd-s.flowBlend),0.f,1.f)); }
DEV FlowNode sample_flow(const Scene &s,float r) {
    float part=clamp((r-float(s.stop))/(s.outer-float(s.stop)),0.f,1.f)*(tableSize-1);
    int ix=lo(int(part),tableSize-2); float t=part-ix; FlowNode a=s.flow[ix], b=s.flow[ix+1];
    return {lerp(a.rho,b.rho,t),lerp(a.chi,b.chi,t),lerp(a.tau,b.tau,t),lerp(a.ur,b.ur,t)}; }
DEV float local_energy(State<float> y,float pt,const Metric<float> &m,const Scene &s,const Photon &ray,bool equatorial) {
    float r=m.r, blend=circular_blend(r,s), energy=0;
    V<float> x=y.x; Four<float> radial{0,{x.x*m.r*m.inv,x.y*m.r*m.inv,m.l.z}}, az{0,{-x.y,x.x,0}}, time{1,{}};
    if(blend>0) {
        Four<float> u=time+az*omega(r,s); float norm=-m.dot(u,u);
        if(norm>0) energy=blend*(-pt-y.p.dot(u.v))/sqrtf(norm);
    }
    if(blend==1) return energy;
    auto gas=sample_flow(s,r); double em=s.gasB/(1+s.gasK*cbrt(double(gas.rho))), lm=s.gasEll*em;
    if(equatorial) {
        double a=s.a,r2=double(r)*r, del=(r-s.rh)*(r-(2-s.rh)), eg=ray.energy, lg=ray.angular;
        double bg=lg-a*eg, bm=lm-a*em, kg=ray.carter, dm=r2+bm*bm;
        double pg=eg*r2-a*bg, pm=em*r2-a*bm, sg=sqrt(hi(0.,fma(pg,pg,-del*kg))), sm=sqrt(hi(0.,fma(pm,pm,-del*dm)));
        auto v=y.p-m.l*(m.f*(pt+m.l.dot(y.p)));
        double contraction=x.dot(v)<0 && pg+sg>0 && pm+sm>0?
            pm*kg/(pg+sg)+sg*dm/(pm+sm):(pg*pm+sg*sm)/del;
        return energy+(1-blend)*float((contraction-bg*bm)/r2);
    }
    float ur=gas.ur,gtt=m.dot(time,time),gtp=m.dot(time,az),gpp=m.dot(az,az),det=gtt*gpp-gtp*gtp;
    float ct=-em-ur*m.dot(radial,time), cp=lm-ur*m.dot(radial,az); Four<float> u=time*((gpp*ct-gtp*cp)/det)+az*((gtt*cp-gtp*ct)/det)+radial*ur;
    float norm=-m.dot(u,u);
    return norm>1e-6f?energy+(1-blend)*(-(pt*u.t+y.p.dot(u.v))/sqrtf(norm)):energy;
}
struct Color { V<float> rgb{},transmission{1.f,1.f,1.f}; };
DEV float maximum(V<float> c) { return hi(c.x,hi(c.y,c.z)); }
DEV bool clip_span(float a,float b,float lower,float upper,float &t0,float &t1) {
    float d=b-a; if(d==0) return a>=lower && a<=upper;
    float p=(lower-a)/d,q=(upper-a)/d; t0=hi(t0,lo(p,q)); t1=lo(t1,hi(p,q)); return t1>t0;
}
DEV V<float> spectral_sample(const V<float> *table,float temp) {
    float u=clamp(log2f(temp/float(spectrumLow))/log2f(float(spectrumHigh/spectrumLow)),0.f,1.f)*(tableSize-1);
    int k=lo(int(u),tableSize-2); return table[k]+(table[k+1]-table[k])*(u-k); }
DEV V<float> chromaticity(const Scene &s,float temp) { return spectral_sample(s.spectra,temp); }
DEV void emit_disk(Color &out,const Scene &s,float temp,float energy,float optical,float shock) {
    V<float> tau=s.extinction*optical, alpha{-expm1f(-tau.x),-expm1f(-tau.y),-expm1f(-tau.z)};
    if(temp>0) {
        float g=1/energy, heated=temp*(1.f+.32f*s.chromosphere*shock); float observed=heated*powf(g,s.shift), ratio=heated/s.tempRef;
        float power=s.tempFalloff==1.f?ratio*ratio*ratio*ratio:powf(ratio,4*s.tempFalloff);
        float thermal=power*powf(g,s.beam); V<float> visible=spectral_sample(s.spectra+tableSize,observed);
        V<float> emission=visible*(1-s.nirMix)+chromaticity(s,observed)*(thermal*s.nirMix); out.rgb=out.rgb+emission*out.transmission*alpha;
    }
    out.transmission=out.transmission*(V<float>{1,1,1}-alpha);
}
DEV float disk_temperature(const Scene &s,float r) {
    float part=clamp((r-float(s.stop))/(s.outer-float(s.stop)),0.f,1.f)*(tableSize-1);
    int ix=lo(int(part),tableSize-2); return lerp(s.temperatures[ix],s.temperatures[ix+1],part-ix);
}
DEV float hotspot_gain(const Scene &s,float r,V<float> x,float phi) {
    float d2=r*r+s.hotR*s.hotR-2*r*s.hotR*cosf(phi-s.hotAngle)+x.z*x.z;
    return 1+(s.hotBoost-1)*expf(-d2/(2*s.hotWidth*s.hotWidth));
}
DEV float midplane_temperature(const Scene &s,float r,V<float> x,float phi) {
    float temp=disk_temperature(s,r); return s.hotspot?temp*hotspot_gain(s,r,x,phi):temp; }
DEV void sample_mhd_structure(float r,float phi,float z,float tCks,const Scene &s,
                              float &zonalRing,float &shockSheet,float &coldDust,float &rhoStream) {
    FlowNode fn=sample_flow(s,r); float lr=logf(r), turn=float(2*pi), om=omega(r,s);
    float z1=noise(18*lr,.3f,.7f), z2=noise(48*lr+3.1f,1.7f,.2f), z3=noise(118*lr+7.4f,2.9f,1.1f);
    zonalRing=exp2f(s.zonalStrength*(.48f*z1+.34f*z2+.18f*z3));
    float advPhi=phi-fn.chi-.0012f*(tCks-fn.tau), shear=(advPhi-.35f*s.winding*om)/turn+128.f;
    rhoStream=fn.rho/s.flowDensity*(1+.5f*noise<16>(1.3f,16.f*(advPhi/turn+128.f),.1f));
    float wx=noise<16>(14*lr,16*shear,1.5f*z), wy=noise<16>(14*lr+5.2f,16*shear+8,1.5f*z+3.1f);
    float u=38*lr+1.35f*wx, v=32*((advPhi-s.winding*om+.048f*wy)/turn+128.f), w=3.8f*z; float fbm=0,ridge=0,amp=.54f;
    for(int j=0;j<s.octaves;++j) {
        float n=noise<32>(u,v,w,j); fbm+=amp*n; float sheet=hi(0.f,1-2.25f*fabsf(n)); ridge+=amp*sheet*sheet;
        u=2.07f*u+4.3f; v*=2; w=2.05f*w+1.9f; amp*=.54f;
    }
    shockSheet=ridge*s.turbulence; coldDust=clamp(.52f-1.15f*fbm+.42f*wx,0.f,1.6f);
}
DEV void sample_thin_layer(State<float> y,float pt,float tCks,float length,bool wind,const Scene &s,const Photon &ray,Color &out) {
    Metric<float> m(y.x,float(s.a)); float r=m.r;
    if(r<s.inner || r>=s.outer) return;
    float phi=atan2f(y.x.y,y.x.x), H=wind?height(r,s):0, z=wind?y.x.z/H:0;
    if(wind && (fabsf(z)>=1 || noise<16>(17.f*logf(r)+4.2f,(phi-s.winding*omega(r,s))*float(16/(2*pi)),2.1f*z+1.7f)<=.24f)) return;
    float zr,shock,dust,rhoS; sample_mhd_structure(r,phi,z,tCks,s,zr,shock,dust,rhoS);
    if(wind && shock<=.24f) return;
    float excess=hi(0.f,r-s.stable)/s.radialScale; float density=lerp(rhoS,zr*(.18f+4*shock)*expf(-excess*sqrtf(excess)),circular_blend(r,s));
    float onset=lerp(s.plunge,1.f,smooth(clamp((r-s.stable)/.1f,0.f,1.f)))*
                smooth(clamp((r-s.inner)/.1f,0.f,1.f))*smooth(clamp((s.outer-r)/(.14f*s.outer),0.f,1.f));
    float energy=local_energy(y,pt,m,s,ray,!wind);
    if(!(energy>0) || !isfinite(energy)) return;
    float temp=midplane_temperature(s,r,y.x,phi), optical=s.tau*density*onset*powf(hi(r,.5f*s.stable)/s.stable,-s.slope);
    if(wind) {
        bool cold=dust>.53f; temp*=cold?.38f:1.12f+.42f*shock; optical*=length*energy/H*(cold?.42f:.12f)*(shock-.24f); if(cold) shock=0;
    } else { temp*=.72f+.62f*shock; optical*=s.coreH/.0032f*energy/hi(fabsf(y.p.z),1e-7f); }
    emit_disk(out,s,temp,energy,optical,shock);
}
DEV void integrate_wind(State<float> a,State<float> delta,float r0,float r1,float pt,float tCks,float dt,float h,
                        float loT,float hiT,const Scene &s,const Photon &ray,Color &out) {
    if(s.opening==0 || !(hiT>loT) || maximum(out.transmission)<1e-5f) return;
    float t0=loT,t1=hiT, z0=a.x.z/height(r0,s), z1=(a.x.z+delta.x.z)/height(r1,s);
    if(!clip_span(r0,r1,s.inner,s.outer,t0,t1) || !clip_span(z0,z1,-1,1,t0,t1)) return;
    constexpr int pieces=3; float span=(t1-t0)/pieces;
    for(int i=0;i<pieces;++i) { float t=t0+(i+.5f)*span; sample_thin_layer(a+delta*t,pt,fmaf(t,dt,tCks),h*span,true,s,ray,out); }
}
DEV __noinline__ void transfer(State<float> a,State<float> b,float r0,float r1,float h,float pt,float tCks,float dt, const Scene &s,const Photon &ray,Color &out) {
    if(lo(r0,r1)>=s.outer || hi(r0,r1)<=s.inner || maximum(out.transmission)<1e-5f) return;
    if(s.coreH>0) {
        State<float> delta=b-a;
        if((a.x.z>=0)!=(b.x.z>=0)) {
            float cr=a.x.z/(a.x.z-b.x.z); integrate_wind(a,delta,r0,r1,pt,tCks,dt,h,0,cr,s,ray,out);
            sample_thin_layer(a+delta*cr,pt,fmaf(cr,dt,tCks),0,false,s,ray,out); integrate_wind(a,delta,r0,r1,pt,tCks,dt,h,cr,1,s,ray,out);
        } else if(lo(fabsf(a.x.z),fabsf(b.x.z))<s.windBound*hi(r0,r1)) integrate_wind(a,delta,r0,r1,pt,tCks,dt,h,0,1,s,ray,out);
        return;
    }
    float t0=0,t1=1,len=0; int pieces=1;
    if(s.opening==0) { if((a.x.z>=0)==(b.x.z>=0)) return; t0=t1=a.x.z/(a.x.z-b.x.z); }
    else {
        float broad=hi(r0,r1)*s.opening*(s.flare<1?1.6f:4.5f);
        if(lo(a.x.z,b.x.z)>broad || hi(a.x.z,b.x.z)<-broad) return;
        if(!clip_span(r0,r1,s.inner,s.outer,t0,t1) || !clip_span(a.x.z/height(r0,s),b.x.z/height(r1,s),-1,1,t0,t1)) return;
        pieces=3; len=h*(t1-t0)/pieces;
    }
    for(int j=0;j<pieces;++j) {
        float jit=.14f*sinf(a.x.x+1.618f*a.x.y+2.39996f*j), t=lerp(t0,t1,(j+.5f+jit)/pieces);
        State<float> y=a+(b-a)*t; Metric<float> m(y.x,float(s.a)); float r=m.r;
        if(r<=s.inner || r>=s.outer) continue;
        float temp=disk_temperature(s,r), energy=local_energy(y,pt,m,s,ray,s.opening==0);
        if(!(energy>0) || !isfinite(energy)) continue;
        float phi=(s.turbulence>0 || s.hotspot)?atan2f(y.x.y,y.x.x):0.f;
        float taper=smooth(clamp((s.outer-r)/(.14f*s.outer),0.f,1.f))*smooth(clamp((r-s.inner)/.1f,0.f,1.f)), density=1.f,z=0.f;
        if(s.opening>0) {
            z=clamp(y.x.z/height(r,s),-1.f,1.f); density=.8359191f*expf(-2.f*z*z);
            if(r>=s.stable) temp*=1-s.verticalCool*powf(fabsf(z),1.6f);
        }
        if(s.turbulence>0) {
            FlowNode fn=sample_flow(s,r);
            float shear=(phi-fn.chi-.0012f*(fmaf(t,dt,tCks)-fn.tau)-s.winding*omega(r,s))/float(2*pi)+100.f, logr=logf(r);
            float warp=.52f*noise<8>(6.5f*logr,(phi+float(pi))*8/float(2*pi),.5f);
            float nx=34.f*logr+.75f*warp, ny=64.f*shear, nz=3.4f*z, fbm=0,ridge=0,amp=.56f;
            for(int k=0;k<s.octaves;++k) {
                float cell=noise<64>(nx,ny,nz,k); fbm+=amp*cell; ridge+=amp*(.45f-fabsf(cell));
                nx=2.05f*nx+7.1f; ny*=2; nz=2*nz+3.7f; amp*=.53f;
            }
            float fine=noise<16>(92.f*logr+.2f*warp,16.f*shear,z), turb=.46f*fbm+.36f*ridge+.18f*fine;
            density*=exp2f(5.4f*s.turbulence*turb)*lerp(fn.rho/s.flowDensity,1.f,circular_blend(r,s)); temp*=exp2f(.56f*s.turbulence*turb);
        }
        if(s.hotspot && r>=s.stable) temp*=hotspot_gain(s,r,y.x,phi);
        float optical=s.tau*powf(hi(r,.5f*s.stable)/s.stable,-s.slope)*taper*density*
                      lerp(s.plunge,1.f,smooth(clamp((r-s.stable)/.1f,0.f,1.f)));
        optical*=s.opening>0?len*energy/height(r,s):energy/hi(fabsf(y.p.z),1e-7f); emit_disk(out,s,temp,energy,optical,0);
    }
}
DEV void cubic(float t,float (&w)[4]) { float t2=t*t,t3=t2*t; w[0]=-.5f*t+t2-.5f*t3; w[1]=1-2.5f*t2+1.5f*t3; w[2]=.5f*t+2*t2-1.5f*t3; w[3]=-.5f*t2+.5f*t3; }
DEV V<float> cross(V<float> a,V<float> b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
struct CubeFace { int id; float u,v,jacobian; V<float> w,up,right; };
DEV CubeFace cube_face(V<float> d) {
    float ax=fabsf(d.x),ay=fabsf(d.y),az=fabsf(d.z);
    if(ax>=ay && ax>=az) return {d.x<0?1:0,d.y/ax,d.z/ax,ax*ax*ax,{copysignf(1,d.x),0,0},{0,0,1},{0,1,0}};
    if(ay>=az) return {d.y<0?3:2,d.x/ay,d.z/ay,ay*ay*ay,{0,copysignf(1,d.y),0},{0,0,1},{1,0,0}};
    return {d.z<0?5:4,d.x/az,d.y/az,az*az*az,{0,0,copysignf(1,d.z)},{0,1,0},{1,0,0}};
}
DEV V<float> star_spectrum(const Scene &s,unsigned seed,float g) {
    float u=random01(seed+3),q=random01(seed+4); constexpr float2 ranges[]={{5200,7200},{10500,26000},{3600,4800},{2550,3400}};
    const auto range=ranges[u<.54f?0:u<.76f?1:u<.92f?2:3]; float temp=5800.f*powf(lerp(range.x,range.y,q)/5800.f,s.starDiversity);
    return chromaticity(s,temp*g);
}
DEV V<float> procedural_stars(const Scene &s,V<float> d,float g) {
    CubeFace face=cube_face(d); V<float> rgb{};
    constexpr int grid[]{2800,1250,520,210};
    constexpr float baseChance[]{.028f,.012f,.014f,.0085f}, brightness[]{.78f,2.9f,12.f,44.f};
    float gal=.48f+1.10f*expf(-fabsf(d.z)*5.f);
    for(int k=0;k<4;++k) {
        int n=grid[k]; float chance=baseChance[k]*s.starDensity*(k<2?gal:.68f+.55f*gal);
        float x=(face.u+1)*(.5f*n),y=(face.v+1)*(.5f*n), cell=2.f/n; int ix=int(x),iy=int(y);
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            int i=ix+dx,j=iy+dy,id=face.id; CubeFace cf=face;
            if(i<0 || j<0 || i>=n || j>=n) {
                cf=cube_face((face.w+face.right*((i+.5f)*cell-1)+face.up*((j+.5f)*cell-1)).unit());
                id=cf.id; i=clamp(int((cf.u+1)*(.5f*n)),0,n-1); j=clamp(int((cf.v+1)*(.5f*n)),0,n-1);
            }
            unsigned seed=hash(unsigned(i)*0x9e3779b9u^unsigned(j)*0xc2b2ae35u^unsigned(8*id+k+1)*0x85ebca6bu);
            if((seed>>8)*0x1p-24f>=chance) continue;
            float sx=(i+.10f+.80f*random01(seed+1))*cell-1, sy=(j+.10f+.80f*random01(seed+2))*cell-1, q=random01(seed+7);
            float core=k==0?.105f:k==1?.088f:k==2?.068f*(.70f+.75f*q*q):.042f*(.72f+.68f*q);
            float sigma=core*cell*sqrtf(cf.jacobian), maxAng=sigma*(k<2?3.6f:5.6f);
            if(id==face.id && (fabsf(sx-face.u)>3.2f*maxAng || fabsf(sy-face.v)>3.2f*maxAng)) continue;
            auto center=(cf.w+cf.right*sx+cf.up*sy).unit(); V<float> delta=d-center;
            float d2=delta.dot(delta)/(sigma*sigma); if(d2>(k<2?12.96f:31.36f)) continue;
            float f=random01(seed+11), peak=brightness[k]*lerp(.42f,1.65f,f*f);
            float profile=expf(-.5f*d2)+(k>=2?(k==3?.13f:.075f)*powf(1+d2/2.2f,-2.f):0.f);
            rgb=rgb+star_spectrum(s,seed,g)*(peak*profile);
        }
    }
    return rgb;
}
DEV V<float> sky_nebula(const Scene &s,V<float> d,float scale,float g) {
    if(scale<=0.f) return {};
    float plane=expf(-fabsf(d.z)*8.5f); if(plane<.003f) return {};
    float rift=noise(d.x*9.f+3.1f,d.y*9.f-2.4f,d.z*16.f), fine=noise(d.x*34.f,d.y*34.f,d.z*42.f);
    float dustMask=smooth(clamp(.52f+1.25f*rift+.30f*fine,0.f,1.f));
    return chromaticity(s,5400.f*g)*(.018f*plane*dustMask*scale); }
DEV V<float> lens_source(const Scene &s,V<float> dir,float g) {
    if(s.targetType==0 || s.targetFlux==0 || dir.dot(s.targetAxis)<.94f) return {};
    V<float> delta=dir-s.targetAxis; float u=delta.dot(s.targetRight)/s.targetSigma, v=delta.dot(s.targetUp)/s.targetSigma;
    float r2=delta.dot(delta)/(s.targetSigma*s.targetSigma); if(r2>36.f) return {};
    if(s.targetType==1) {
        float cl=hi(0.f,.55f+noise(4.5f*u,4.5f*v,.6f)+.5f*noise(11.f*u,11.f*v,1.9f));
        return (chromaticity(s,4600.f*g)*expf(-2.6f*r2)+chromaticity(s,s.targetKelvin*g)*(expf(-.55f*r2)*(.38f+.62f*cl)))*s.targetFlux;
    }
    if(s.targetType==2) return chromaticity(s,s.targetKelvin*g)*(s.targetFlux*powf(1+r2,-2.3f));
    if(s.targetType==3) {
        float bulge=expf(-3.4f*r2), th=atan2f(v,u), rad=sqrtf(r2);
        float arm=hi(0.f,cosf(2.f*th-4.2f*logf(rad+.18f))+.35f*noise(6.f*u,6.f*v,1.1f)); float diskEnv=expf(-.55f*r2)*(1.f-expf(-4.f*r2))*arm;
        return (chromaticity(s,4600.f*g)*(1.15f*bulge)+chromaticity(s,hi(8500.f,s.targetKelvin)*g)*(.72f*diskEnv))*s.targetFlux;
    }
    float u1=u-.32f,u2=u+.32f,v1=v-.13f,v2=v+.13f;
    return (chromaticity(s,s.targetKelvin*g)*expf(-2.6f*(u1*u1+v1*v1))+chromaticity(s,4300.f*g)*(.58f*expf(-3.6f*(u2*u2+v2*v2))))*s.targetFlux; }
DEV __noinline__ V<float> sky_color(const Scene &s,V<float> n,float pt) {
    if(s.starScale==0) return {};
    const float *m=s.skyMatrix;
    V<float> d{V<float>{m[0],m[1],m[2]}.dot(n),V<float>{m[3],m[4],m[5]}.dot(n),V<float>{m[6],m[7],m[8]}.dot(n)};
    float g=-1/pt; V<float> rgb=V<float>{.00016f,.00017f,.00019f}+procedural_stars(s,d,g)+sky_nebula(s,d,s.galacticBand,g);
    if(s.sky) {
        float az=atan2f(d.y,d.x)/float(2*pi), lat=asinf(clamp(d.z,-1.f,1.f))/float(pi);
        V<float> cat{}; float u=(.5f-az)*s.skyW-.5f,v=(.5f-lat)*s.skyH-.5f, wx[4],wy[4], px=floorf(u),py=floorf(v);
        cubic(u-px,wx); cubic(v-py,wy);
        for(int j=0;j<4;++j) for(int i=0;i<4;++i) {
            float4 col=tex2D<float4>(s.sky,(px+i-.5f)/s.skyW,(py+j-.5f)/s.skyH); cat=cat+V<float>{col.x,col.y,col.z}*(wx[i]*wy[j]);
        }
        rgb=rgb+V<float>{hi(0.f,cat.x),hi(0.f,cat.y),hi(0.f,cat.z)};
    }
    return (rgb+lens_source(s,n,g))*(s.starScale*g*g*g*g); }
struct Transport {
    V<float> rgb,direction,transmission{1,1,1}; float pt=0; int end=0; bool critical=false,retried=false;
};
template<class T> struct Ray : Transport { T nearest,error,worstRadius; double coordinateTime; };
HD void init_cky_invariants(State<double> y,double pt,double a,double &E,double &Lz,double &K) {
    E=-pt; Lz=y.x.x*y.p.y-y.x.y*y.p.x;
    Four<double> v{-a*y.p.z,{y.x.y*y.p.z-y.x.z*y.p.y,y.x.z*y.p.x-y.x.x*y.p.z,Lz+a*pt}}; K=hi(0.,Metric<double>(y.x,a).dot(v,v));
}
DEV __noinline__ bool capture_certified(double r1,double E,double L,double K,const Scene &s) {
    if(!(E>0) || !(K>=0)) return false;
    struct Bounds {
        double low,high;
        DEV Bounds(double n):low(n),high(n) {}
        DEV Bounds(double l,double h):low(l),high(h) {}
        DEV Bounds operator+(Bounds b) const { return {__dadd_rd(low,b.low),__dadd_ru(high,b.high)}; }
        DEV Bounds operator-(Bounds b) const { return {__dsub_rd(low,b.high),__dsub_ru(high,b.low)}; }
        DEV Bounds operator*(Bounds b) const {
            return {lo(lo(__dmul_rd(low,b.low),__dmul_rd(low,b.high)),lo(__dmul_rd(high,b.low),__dmul_rd(high,b.high))),
                    hi(hi(__dmul_ru(low,b.low),__dmul_ru(low,b.high)),hi(__dmul_ru(high,b.low),__dmul_ru(high,b.high)))};
        }
    };
    if(r1<=s.rh) return false;
    Bounds a=s.a, start=s.rh, finish=r1, span=finish-start, two=2., e=E, k=K, l=L;
    auto pot=[&](Bounds r) { auto P=e*(r*r+a*a)-a*l; return P*P-(r*r-two*r+a*a)*k; };
    auto der=[&](Bounds r) { return Bounds(4)*e*r*(e*(r*r+a*a)-a*l)-two*(r-Bounds(1))*k; };
    auto b0=pot(start), b4=pot(finish), d0=der(start), dd0=Bounds(4)*e*(e*(Bounds(3)*start*start+a*a)-a*l)-two*k;
    double margin=1e-5*E*E*r1*r1*r1*r1;
    return b0.low>margin && (b0+span*d0*Bounds(.25)).low>margin &&
           (b0+span*d0*Bounds(.5)+span*span*dd0*Bounds(__ddiv_rd(1.,12.),__ddiv_ru(1.,12.))).low>margin &&
           (b4-span*der(finish)*Bounds(.25)).low>margin && b4.low>margin;
}
DEV __noinline__ bool exterior_step(State<double> y,double pt,double a,double exit,V<float> &dir,double &elapsed) {
    const double x[]{y.x.x,y.x.y,y.x.z}, p[]{y.p.x,y.p.y,y.p.z}; auto jump=kerrlux::try_exterior_jump(x,p,pt,a,exit);
    if(!jump.accepted) return false;
    V<double> xEnd{jump.x[0],jump.x[1],jump.x[2]}, pEnd{jump.p[0],jump.p[1],jump.p[2]}; Metric<double> end(xEnd,a);
    dir=(pEnd-end.l*(end.f*(pt+end.l.dot(pEnd)))).as<float>().unit()*(-1.f); elapsed=jump.dtRetarded+exit-Metric<double>(y.x,a).r;
    return true;
}
template<class T,bool Diagnostic,bool Tight=Diagnostic,int MaxSteps=32768>
DEV Ray<T> trace(const Scene &s,T sx,T sy) {
    double pt0,E0=0,Lz0=0,K0=0,tCks=0; auto initial=launch(s.cam,s.a,double(sx),double(sy),pt0);
    T pt=T(pt0),a=T(s.a); State<T> y=initial.template as<T>(),rem{};
    if constexpr(!Diagnostic) init_cky_invariants(initial,pt0,s.a,E0,Lz0,K0);
    Color color; T nearest=T(1e9),error=0,worstRadius=0,exit=Diagnostic?T(s.escape):hi(T(s.escape),T(512));
    float winding=0; V<float> lastDir{},escapeDir{}; bool tracked=false; [[maybe_unused]] int end=0; Metric<T> m(y.x,a);
    for(int step=0;step<MaxSteps;++step) {
        T r=m.r, L=pt+m.l.dot(y.p); V<T> vel=y.p-m.l*(m.f*L); nearest=lo(nearest,r);
        if constexpr(Diagnostic) {
            auto comp=y.template as<double>()-rem.template as<double>();
            double res=abs(Metric<double>(comp.x,s.a).ham(comp,double(pt)))/(double(pt)*double(pt));
            if(res>error) { error=T(res); worstRadius=r; }
        }
        if(r<=T(s.stop)) { end=-1; break; }
        if(r>=exit && y.x.dot(vel)<0) {
            end=1; if constexpr(!Diagnostic) escapeDir=vel.template as<float>().unit()*(-1.f); break;
        }
        if(!Diagnostic && maximum(color.transmission)<1e-5f) { end=2; break; }
        if constexpr(!Diagnostic) {
            if(r>=hi(T(28),T(1.05f*s.outer)) && r<exit && y.x.dot(vel)<0) {
                auto yc=y.template as<double>()-rem.template as<double>(); double elapsed;
                if(exterior_step(yc,pt,s.a,exit,escapeDir,elapsed)) { tCks-=elapsed; end=1; break; }
            }
        }
        T speed=hi(T(.1),positive_sqrt(vel.dot(vel))), scale=hi(r-T(s.rh),T(.30)*r);
        T factor=r<T(4.2)?T(.012):r<T(6)?T(.018):Tight?T(.020):r<T(8)?T(.036):r<T(60)?T(.058):T(.075);
        if constexpr(!Diagnostic) {
            if(r<T(25)) {
                auto dir=vel.template as<float>()*(1.f/float(speed));
                if(tracked && winding<1.61f) { auto d=cross(lastDir,dir); winding+=sqrtf(d.dot(d)); }
                lastDir=dir; tracked=true;
            }
            if(r<T(6.2) && r<T(s.inner) && (step%8==0)) {
                V<T> dr{r*y.x.x*m.invDen,r*y.x.y*m.invDen,(m.r2+a*a)*m.l.z*m.invDen};
                if(dr.dot(vel)>0 && capture_certified(double(r),E0,Lz0,K0,s)) { nearest=T(s.rh); end=-1; break; }
            }
        }
        T h=lo(factor*scale*(T(1)+T(.025)*r),T(Tight?.13:.165)*r)/speed;
        if constexpr(!Diagnostic) {
            if(s.opening>0 && r<T(s.outer*1.35f) && abs(y.x.z)<T(s.coreH>0?1.5f*s.windBound:s.opening*5)*r) {
                float H=height(float(r),s); h=lo(h,hi(T(.26f*H),abs(y.x.z)-T(.75f*H))/(abs(vel.z)+T(.025)*speed)); }
        }
        State<T> delta; T dt=0;
        if constexpr(std::is_same<T,float>::value) {
            if(s.precision==0 && r<T(5.2)) {
                double dtd=0; delta=precise_increment(y.template as<double>()-rem.template as<double>(),double(pt),s.a,-double(h),dtd).template as<float>();
                dt=float(dtd);
            } else delta=rk4_step(y,m,pt,a,-h,dt);
        } else delta=rk4_step(y,m,pt,a,-h,dt);
        State<T> inc=delta-rem, next=y+inc; rem=(next-y)-inc; Metric<T> mNext(next.x,a);
        if constexpr(!Diagnostic) {
            if(s.tau>0 && r<T(s.outer)+h*speed) {
                T rNext=mNext.r;
                if(rNext<T(s.stop) && r>rNext) {
                    T f=(r-T(s.stop))/(r-rNext);
                    transfer(y.template as<float>(),(y+(next-y)*f).template as<float>(),r,s.stop,h*f,pt,tCks,dt*f,s,{E0,Lz0,K0},color);
                } else transfer(y.template as<float>(),next.template as<float>(),r,rNext,h,pt,tCks,dt,s,{E0,Lz0,K0},color);
            }
        }
        y=next; m=mNext; tCks+=dt;
    }
    return {{color.rgb,escapeDir,color.transmission,float(pt),end,nearest<T(6.2) || winding>1.6f},nearest,error,worstRadius,tCks};
}
struct Tile { int x,y; };
template<class T,int MaxSteps=32768> DEV __noinline__ Transport trace_pixel(const Scene &s,T x,T y) {
    T pitch=2*T(s.cam.tanHalf)/s.canvasWidth;
    return trace<T,false,false,MaxSteps>(s,(x+T(s.offsetX)-T(s.canvasWidth)*T(.5))*pitch+T(s.panX),
                                       (T(s.canvasHeight)*T(.5)-T(s.offsetY)-y)*pitch+T(s.panY));
}
DEV __noinline__ Transport retry_path(const Scene &s,double x,double y) { auto ray=trace_pixel<double,262144>(s,x,y); ray.retried=true; return ray; }
template<class T> DEV Transport solve_path(const Scene &s,float x,float y) { auto ray=trace_pixel(s,T(x),T(y)); return ray.end==0?retry_path(s,x,y):ray; }
DEV Transport mix_transport(Transport a,Transport b,float t) { return {a.rgb+(b.rgb-a.rgb)*t,a.direction+(b.direction-a.direction)*t,
            a.transmission+(b.transmission-a.transmission)*t,lerp(a.pt,b.pt,t),a.end,a.critical || b.critical};
}
struct Footprint {
    Transport a,b,c,d;
    DEV Transport sample(float u,float v) const { return mix_transport(mix_transport(a,b,u),mix_transport(c,d,u),v); }
    DEV bool agrees() const {
        return a.end!=0 && a.end==b.end && a.end==c.end && a.end==d.end &&
               a.critical==b.critical && a.critical==c.critical && a.critical==d.critical;
    }
};
DEV float max_channel(V<float> rgb) { return hi(fabsf(rgb.x),hi(fabsf(rgb.y),fabsf(rgb.z))); }
DEV bool transport_close(Transport p,Transport a) {
    return a.end==p.end && a.critical==p.critical && max_channel(a.transmission-p.transmission)<.0025f &&
           max_channel(a.rgb-p.rgb)<.0035f*max_channel(a.rgb)+.000035f &&
           (a.end!=1 || max_channel(a.direction-p.direction)<.000006f);
}
DEV V<float> shade(const Scene &s,Transport ray) { return ray.end==1 && s.starScale>0?ray.rgb+sky_color(s,ray.direction.unit(),ray.pt)*ray.transmission:ray.rgb; }
constexpr int anchorWidth=9, anchorCount=145, patchWidth=4;
template<class T> __global__ void sample_anchors(Scene scene,const Tile *tiles,Transport *anchors) {
    Tile tile=tiles[blockIdx.x];
    for(int j=threadIdx.x;j<anchorCount;j+=blockDim.x) {
        int x=j<81?4*(j%9):4*((j-81)%8)+2, y=j<81?4*(j/9):4*((j-81)/8)+2;
        anchors[blockIdx.x*anchorCount+j]=solve_path<T>(scene,float(tile.x+x),float(tile.y+y));
    }
}
template<class T> DEV T group_sum(T x,unsigned mask) { x+=__shfl_xor_sync(mask,x,1); x+=__shfl_xor_sync(mask,x,2); return x; }
struct SharedTransport {
    float fields[12][25];
    DEV void put(int i,const Transport &p) {
        const float values[]{p.rgb.x,p.rgb.y,p.rgb.z,p.direction.x,p.direction.y,p.direction.z,
                             p.transmission.x,p.transmission.y,p.transmission.z,p.pt,__int_as_float(p.end),float(p.critical)};
        #pragma unroll
        for(int k=0;k<12;++k) fields[k][i]=values[k];
    }
    DEV Transport get(int i) const {
        return {{fields[0][i],fields[1][i],fields[2][i]},{fields[3][i],fields[4][i],fields[5][i]},
                {fields[6][i],fields[7][i],fields[8][i]},fields[9][i],__float_as_int(fields[10][i]),fields[11][i]!=0};
    }
    DEV Footprint corners(int i) const { return {get(i),get(i+1),get(i+5),get(i+6)}; }
};
DEV Footprint patch_bounds(const Transport *a,int k) { return {a[k],a[k+1],a[k+9],a[k+10]}; }
DEV __noinline__ bool use_patch(const Transport *a,int k,int patch) {
    auto f=patch_bounds(a,k);
    return f.agrees() && !f.a.critical && transport_close(f.sample(.5f,.5f),a[81+patch]);
}
DEV __noinline__ bool pixel_agrees(const SharedTransport &grid,int j) { return grid.corners(j).agrees(); }
template<class T> DEV __noinline__ bool use_pixel(const Scene &s,const SharedTransport &grid,int j,int x,int y,
                                                 unsigned long long &checks) {
    if(!pixel_agrees(grid,j)) return false;
    auto center=solve_path<T>(s,x+.5f,y+.5f); checks+=1+center.retried;
    return transport_close(grid.corners(j).sample(.5f,.5f),center);
}
struct Pixel { V<float> rgb; unsigned spp; int bad,critical,retries; unsigned long long solved; };
template<class T,bool Reuse> DEV __noinline__ Pixel sample_pixel(const Scene &s,const Footprint *f,int x,int y,
                                                               float u0,float v0,float uvScale,unsigned mask,int lane) {
    unsigned seed=hash(unsigned(y+s.offsetY)*s.canvasWidth+x+s.offsetX);
    float jx=random01(seed),jy=random01(seed^0xadc83b19u),sumY=0,sumY2=0; V<float> sum{};
    int prev=0,target=s.sppMin,cap=0,esc=0,bad=0,close=0,retried=0; unsigned long long solved=0;
    while(true) {
        for(int q=prev+lane;q<target;q+=4) {
            float u=jx+.7548776662466927f*q, v=jy+.5698402909980532f*q; u-=floorf(u); v-=floorf(v);
            Transport ray=Reuse?f->sample(u0+u*uvScale,v0+v*uvScale):solve_path<T>(s,float(x)+u,float(y)+v);
            if constexpr(!Reuse) { solved+=1+ray.retried; retried+=ray.retried; }
            V<float> rgb=shade(s,ray); sum=sum+rgb; float Y=rgb.dot({.2126f,.7152f,.0722f});
            sumY+=Y; sumY2+=Y*Y; cap+=ray.end==-1; esc+=ray.end==1; bad+=ray.end==0; close+=ray.critical;
        }
        if(target==s.sppMax) break;
        float mean=group_sum(sumY,mask)/target,var=hi(0.f,group_sum(sumY2,mask)/target-mean*mean);
        if(group_sum(close,mask)==0 && !(group_sum(cap,mask)>0 && group_sum(esc,mask)>0) &&
           sqrtf(var/target)<.12f*fabsf(mean)+.004f) break;
        prev=target; target=lo(s.sppMax,target*2);
    }
    return {{group_sum(sum.x,mask),group_sum(sum.y,mask),group_sum(sum.z,mask)},unsigned(target),
            group_sum(bad,mask),group_sum(close,mask),group_sum(retried,mask),group_sum(solved,mask)};
}
template<class T> __global__ void render_tiles(Scene scene,const Tile *tiles,const Transport *anchors,
                                              V<float> *out,unsigned long long *counts,unsigned *sampleMap) {
    constexpr int lanes=4; int tileIndex=blockIdx.x/32, patch=2*(blockIdx.x%32)+threadIdx.x/64;
    int localX=(patch%8)*patchWidth, localY=(patch/8)*patchWidth; Tile tile=tiles[tileIndex];
    int x0=tile.x+localX,y0=tile.y+localY; bool active=x0<scene.width && y0<scene.height;
    int local=threadIdx.x%64,pixel=local/lanes,lane=local%lanes; unsigned mask=0xfu<<((threadIdx.x%32)&~3);
    __shared__ SharedTransport grids[2]; auto &grid=grids[threadIdx.x/64];
    bool coarse=false; unsigned long long independent=0;
    const Transport *a=anchors?anchors+tileIndex*anchorCount:nullptr; int k=(patch/8)*anchorWidth+patch%8;
    if(active && anchors) {
        coarse=use_patch(a,k,patch);
        if(!coarse && local<25) {
            auto ray=solve_path<T>(scene,float(x0+local%5),float(y0+local/5)); grid.put(local,ray); independent=1+ray.retried;
        }
    }
    __syncthreads(); int x=x0+pixel%4,y=y0+pixel/4;
    if(!active || x>=scene.width || y>=scene.height) { if(independent) atomicAdd(counts+3,independent); return; }
    int j=(pixel/4)*5+pixel%4, good=0;
    if(anchors && !coarse && lane==0) good=use_pixel<T>(scene,grid,j,x,y,independent);
    Pixel p;
    if(coarse) {
        auto f=patch_bounds(a,k); p=sample_pixel<T,true>(scene,&f,x,y,(pixel%4)*.25f,(pixel/4)*.25f,.25f,mask,lane);
    } else if(__shfl_sync(mask,good,0,lanes)) {
        auto f=grid.corners(j); p=sample_pixel<T,true>(scene,&f,x,y,0,0,1,mask,lane);
    } else p=sample_pixel<T,false>(scene,nullptr,x,y,0,0,1,mask,lane);
    p.solved+=group_sum(independent,mask);
    if(lane==0) {
        int offset=tileIndex*1024+(localY+pixel/4)*32+localX+pixel%4; out[offset]=p.rgb*(1.f/p.spp);
        if(sampleMap) sampleMap[offset]=p.spp|(p.critical?1u<<16:0);
        atomicAdd(counts,static_cast<unsigned long long>(p.spp));
        if(p.bad) atomicAdd(counts+1,static_cast<unsigned long long>(p.bad));
        if(p.critical) atomicAdd(counts+2,1ull);
        if(p.solved) atomicAdd(counts+3,p.solved);
        if(p.retries) atomicAdd(counts+4,static_cast<unsigned long long>(p.retries));
    }
}
template<class Status> void check(Status res,const char *op) { if(int(res)==0) return;
    if constexpr(std::is_same<Status,cudaError_t>::value) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(res));
    else throw std::runtime_error(std::string(op)+": cuFFT error "+std::to_string(res));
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
    cudaArray_t pixels=nullptr; cudaTextureObject_t object=0;
    ~Texture() { if(object) cudaDestroyTextureObject(object); if(pixels) cudaFreeArray(pixels); }
    void upload(const void *raw,int w,int h) {
        if(!raw) return;
        cudaChannelFormatDesc ch=cudaCreateChannelDesc(16,16,16,16,cudaChannelFormatKindFloat); GPU(cudaMallocArray(&pixels,&ch,w,h));
        GPU(cudaMemcpy2DToArray(pixels,0,0,raw,size_t(w)*8,size_t(w)*8,h,cudaMemcpyHostToDevice));
        cudaResourceDesc res{}; res.resType=cudaResourceTypeArray; res.res.array.array=pixels;
        cudaTextureDesc td{}; td.addressMode[0]=cudaAddressModeWrap; td.addressMode[1]=cudaAddressModeClamp;
        td.filterMode=cudaFilterModePoint; td.readMode=cudaReadModeElementType; td.normalizedCoords=1;
        GPU(cudaCreateTextureObject(&object,&res,&td,nullptr));
    }
};
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
struct Crop { int x,y,width,height; };
enum Counter { samples, unresolved, criticalPixels, geodesics, retried, counterCount };
struct RenderReport { double seconds,peakMiB; std::array<unsigned long long,counterCount> counters; };
struct WorkerResult { RenderReport report{}; std::exception_ptr failure; };
double allocation_mib(size_t s,size_t c) { return double(s>c?s-c:0)/1048576.; }
RenderReport render(const Settings &settings,const int *devices,int nDevices,
                    const void *sky,int sw,int sh,float *image,bool verbose,Crop crop={},unsigned *sampleMap=nullptr) {
    std::vector<float> temperature; std::vector<V<float>> spectrum; std::vector<FlowNode> flowTab;
    Scene base=prepare(settings,temperature,spectrum,flowTab);
    base.skyW=sw; base.skyH=sh; base.canvasWidth=settings.width; base.canvasHeight=settings.height;
    if(crop.width>0) { base.width=crop.width; base.height=crop.height; base.offsetX=crop.x; base.offsetY=crop.y; }
    std::vector<Tile> tiles;
    for(int y=0;y<base.height;y+=32) for(int x=0;x<base.width;x+=32) tiles.push_back({x,y});
    std::sort(tiles.begin(),tiles.end(),[](Tile a,Tile b) {
        return hash(unsigned(a.x/32)*0x9e3779b9u+unsigned(a.y/32))<hash(unsigned(b.x/32)*0x9e3779b9u+unsigned(b.y/32));
    });
    size_t total=tiles.size(); constexpr size_t chunk=64;
    std::atomic<size_t> next{0},finished{0}; std::atomic<int> ready{0}; std::atomic<bool> go{false},failed{false};
    std::vector<std::thread> workers; std::vector<WorkerResult> results(nDevices); auto start=Clock::now();
    for(int worker=0;worker<nDevices;++worker) workers.emplace_back([&,worker] {
        int dev=devices[worker]; auto &[report,failure]=results[worker];
        try {
            GPU(cudaSetDevice(dev)); size_t avail,cap; GPU(cudaMemGetInfo(&avail,&cap));
            if(size_t(sw)*sh*8+128*1024*1024>avail) throw std::runtime_error("insufficient free VRAM for sky texture");
            Texture tex; tex.upload(sky,sw,sh); DeviceBuffer<float> dTemp(temperature.size()); DeviceBuffer<FlowNode> dFlow(flowTab.size());
            DeviceBuffer<V<float>> dSpectrum(spectrum.size()),dColors(chunk*1024);
            DeviceBuffer<Tile> dTiles(chunk); DeviceBuffer<unsigned long long> dCounts(counterCount);
            DeviceBuffer<unsigned> dSampleMap(sampleMap?chunk*1024:1); std::vector<unsigned> samples(sampleMap?chunk*1024:0);
            const bool reuse=!settings.exactSubrays && settings.sppMax>1; DeviceBuffer<Transport> anchors(reuse?chunk*anchorCount:1);
            dTemp.upload(temperature); dSpectrum.upload(spectrum); dFlow.upload(flowTab);
            GPU(cudaMemset(dCounts.data,0,5*sizeof(unsigned long long)));
            Scene scene=base; scene.sky=tex.object; scene.temperatures=dTemp.data; scene.spectra=dSpectrum.data; scene.flow=dFlow.data;
            std::vector<V<float>> colors(chunk*1024); size_t curAvail; GPU(cudaMemGetInfo(&curAvail,&cap));
            report.peakMiB=allocation_mib(avail,curAvail); ++ready;
            while(!go && !failed) std::this_thread::yield();
            while(!failed) {
                size_t first=next.fetch_add(chunk); if(first>=total) break;
                size_t n=std::min(chunk,total-first); dTiles.upload(tiles.data()+first,n); Transport *grid=reuse?anchors.data:nullptr;
                auto launch_k=[&](auto prec) {
                    using T=decltype(prec);
                    if(grid) GPU_LAUNCH(sample_anchors<T><<<n,128>>>(scene,dTiles.data,grid));
                    GPU_LAUNCH(render_tiles<T><<<32*n,128>>>(scene,dTiles.data,grid,dColors.data,dCounts.data,sampleMap?dSampleMap.data:nullptr));
                };
                if(scene.precision==2) launch_k(0.); else launch_k(0.f);
                if(reuse) report.counters[geodesics]+=n*anchorCount;
                dColors.download(colors.data(),1024*n);
                if(sampleMap) dSampleMap.download(samples.data(),1024*n);
                for(size_t b=0;b<n;++b) {
                    Tile t=tiles[first+b];
                    for(int y=0;y<std::min(32,base.height-t.y);++y) {
                        size_t output=size_t(t.y+y)*base.width+t.x, input=b*1024+y*32; int w=lo(32,base.width-t.x);
                        std::copy_n(colors.data()+input,w,reinterpret_cast<V<float>*>(image)+output);
                        if(sampleMap) std::copy_n(samples.data()+input,w,sampleMap+output);
                    }
                }
                size_t done=finished.fetch_add(n)+n;
                if(verbose && (done==total || done/(chunk*8)!=(done-n)/(chunk*8)))
                    fprintf(stderr,"%zu/%zu tiles (%.1f%%), %.1fs\n",done,total,100.*done/total,seconds(start));
            }
            auto anchorRays=report.counters[geodesics]; dCounts.download(report.counters.data(),counterCount);
            GPU(cudaMemGetInfo(&curAvail,&cap)); report.peakMiB=std::max(report.peakMiB,allocation_mib(avail,curAvail));
            report.counters[geodesics]+=anchorRays;
        } catch(...) { failure=std::current_exception(); failed=true; }
    });
    while(ready<nDevices && !failed) std::this_thread::yield();
    start=Clock::now(); go=true; for(auto &w:workers) w.join(); RenderReport tot{seconds(start),0,{}};
    for(const auto &[rep,fail]:results) {
        if(fail) std::rethrow_exception(fail);
        for(int i=0;i<counterCount;++i) tot.counters[i]+=rep.counters[i];
        tot.peakMiB=std::max(tot.peakMiB,rep.peakMiB);
    }
    return tot;
}
struct Probe { double x,y; };
template<class T,bool Tight> __global__ void probe_rays(Scene s,const Probe *in,Ray<double> *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { auto r=trace<T,true,Tight>(s,T(in[i].x),T(in[i].y)); out[i]={static_cast<const Transport&>(r),double(r.nearest),double(r.error),double(r.worstRadius),r.coordinateTime}; }
}
std::vector<Ray<double>> probe(const Settings &s,const std::vector<Probe> &probes,bool tight=true) {
    Scene sc=scene_geometry(s); DeviceBuffer<Probe> in(probes.size()); DeviceBuffer<Ray<double>> out(probes.size());
    in.upload(probes); dim3 grid((probes.size()+127)/128);
    if(tight) GPU_LAUNCH(probe_rays<double,true><<<grid,128>>>(sc,in.data,out.data,probes.size()));
    else if(s.precision==2) GPU_LAUNCH(probe_rays<double,false><<<grid,128>>>(sc,in.data,out.data,probes.size()));
    else GPU_LAUNCH(probe_rays<float,false><<<grid,128>>>(sc,in.data,out.data,probes.size()));
    std::vector<Ray<double>> rays(probes.size()); out.download(rays); return rays; }
bool physics_tests(Settings s,int device) {
    GPU(cudaSetDevice(device)); s.cameraR=45; s.inclination=81.5; s.azimuth=s.roll=0;
    s.beta[0]=s.beta[1]=s.beta[2]=0; s.spin=.94; s.eps=.001; s.escape=150; std::vector<Probe> samples;
    for(unsigned j=0;j<40000;++j) {
        double p=2*pi*hash(2*j+827)/4294967296., b=8*sqrt(hash(2*j+25)/4294967296.)/s.cameraR; samples.push_back({b*cos(p),b*sin(p)});
    }
    auto rays=probe(s,samples,false); double error=0,worstR=0; int count=0;
    for(auto ray:rays) if(ray.nearest<3.5) {
        if(ray.error>error) { error=ray.error; worstR=ray.worstRadius; }
        if(ray.end!=0 && ++count==10000) break;
    }
    bool conservation=count==10000 && error<1e-5;
    printf("Hamiltonian |H|/p_t^2: %d rays, max %.8g at r=%.5f M [%s]\n",count,error,worstR,conservation?"PASS":"FAIL");
    s.spin=0; s.cameraR=500; s.inclination=90; s.escape=1000;
    double exact=asin(sqrt(27.)*sqrt(1-2/s.cameraR)/s.cameraR), low=exact*.985, high=exact*1.015;
    const size_t num=1025; samples.resize(num);
    for(size_t j=0;j<num;++j) samples[j]={tan(low+(high-low)*j/(num-1)),0};
    rays=probe(s,samples); size_t at=0; while(at<num && rays[at].end==-1) ++at;
    double meas=low+(high-low)*(double(at)-.5)/(num-1), rel=abs(meas/exact-1); bool angular=at>0 && at<num && rays[at].end==1 && rel<.002;
    printf("Schwarzschild finite shadow: %.10f rad vs %.10f (err %.6f%%) [%s]\n",meas,exact,100*rel,angular?"PASS":"FAIL");
    double beta3[3]{.6*.3/sqrt(.5),.6*.4/sqrt(.5),.6*.5/sqrt(.5)}; std::complex<double> dz20[5]; bool ok20=true;
    for(int k=0;k<5;++k) { kerrlux::SubringOffsetSample smp; ok20&=kerrlux::solve_ring_offset_order(.94,2.4,10.,100.,17.*pi/180.,beta3,20+k,smp); dz20[k]=smp.dz; }
    double gam20=kerrlux::estimate_5image_offset(dz20);
    double spin=.94, ri=isco(spin), x=sqrt(ri), ell=(ri*ri-2*spin*x+spin*spin)/(ri*x-2*x+spin);
    auto sm=kerrlux::make_sonic_model(spin,ell,ri-.15*(ri-1-sqrt(1-spin*spin))); auto se=kerrlux::eval_sonic_offset(sm,1e-14);
    auto ret=kerrlux::solve_killing_returning_operator(.94,2.4,30.,.5);
    bool certAll=ok20 && fabs(gam20-5.029518825291896)<1e-11 && se.certified && ret.certified && ret.ringWorkResidual<1e-14;
    printf("Phase-2 Certified Gates: n=20 Gamma=%.12f, Sonic(|d|=1e-14) cert=%.3e, Returning q=%.5f workRes=%.3e [%s]\n",
           gam20,se.certBound,ret.qNorm,ret.ringWorkResidual,certAll?"PASS":"FAIL");
    fflush(stdout); return conservation && angular && certAll; }
struct FFT {
    cufftHandle handle=0; ~FFT() { if(handle) cufftDestroy(handle); }
    FFT(int h,int w,cufftType type) { GPU(cufftPlan2d(&handle,h,w,type)); }
};
__global__ void pupil(cufftComplex *out,int n,int shape) {
    int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=n*n) return; float x=p%n-n*.5f+.5f,y=p/n-n*.5f+.5f, r=hypotf(x,y), R=64; bool open=r<R;
    if(shape==2) open=fabsf(y)<.8660254f*R && .8660254f*fabsf(x)+.5f*fabsf(y)<.8660254f*R;
    if(shape==3) open=open && r>.25f*R && fabsf(x)>1 && fabsf(y)>1;
    out[p]={open?1.f:0.f,0.f};
}
__global__ void spectrum_product(cufftComplex *img,const cufftComplex *flt,size_t n) {
    size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(p<n) { auto a=img[p],b=flt[p]; img[p]={a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x}; }
}
__global__ void pad_channel(const V<float> *img,float *plane,int w,int h,int nx,int ny,int ch) {
    size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x; if(j>=size_t(nx)*ny) return;
    int x=j%nx,y=j/nx; x=x<w?x:x>=nx-80?0:w-1; y=y<h?y:y>=ny-80?0:h-1; V<float> c=img[size_t(y)*w+x]; plane[j]=ch==0?c.x:ch==1?c.y:c.z;
}
__global__ void mix_channel(V<float> *img,const float *plane,int w,int h,int nx,int ch,float mix,float norm) {
    size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x; if(j>=size_t(w)*h) return;
    V<float> c=img[j]; float *q=ch==0?&c.x:ch==1?&c.y:&c.z; *q=lerp(*q,plane[(j/w)*nx+j%w]*norm,mix); img[j]=c;
}
double optics(const Settings &s,int device,float *raw) {
    if(s.aperture==0 || s.psf==0) return 0;
    GPU(cudaSetDevice(device)); size_t avail,cap,cur; GPU(cudaMemGetInfo(&avail,&cap));
    constexpr int grid=512,radius=80; std::vector<cufftComplex> tf(grid*grid);
    { DeviceBuffer<cufftComplex> z(tf.size()); FFT fft(grid,grid,CUFFT_C2C);
      GPU_LAUNCH(pupil<<<grid*grid/256,256>>>(z.data,grid,s.aperture));
      GPU(cufftExecC2C(fft.handle,z.data,z.data,CUFFT_FORWARD)); z.download(tf); }
    int w=s.width,h=s.height,nx=(w+2*radius+255)/256*256,ny=(h+2*radius+255)/256*256;
    size_t area=size_t(nx)*ny,freq=size_t(nx/2+1)*ny,sz=size_t(w)*h; std::vector<float> kernel(area); double norm=0;
    for(int y=-radius;y<=radius;++y) for(int x=-radius;x<=radius;++x) {
        auto a=tf[((y+grid)%grid)*grid+(x+grid)%grid]; float v=a.x*a.x+a.y*a.y; kernel[size_t((y+ny)%ny)*nx+(x+nx)%nx]=v; norm+=v;
    }
    for(float &v:kernel) v/=float(norm);
    DeviceBuffer<V<float>> img(sz); DeviceBuffer<float> plane(area); DeviceBuffer<cufftComplex> flt(freq),data(freq);
    FFT fwd(ny,nx,CUFFT_R2C),bwd(ny,nx,CUFFT_C2R); plane.upload(kernel); img.upload(reinterpret_cast<const V<float>*>(raw),sz);
    GPU(cufftExecR2C(fwd.handle,plane.data,flt.data));
    for(int ch=0;ch<3;++ch) {
        GPU_LAUNCH(pad_channel<<<(area+255)/256,256>>>(img.data,plane.data,w,h,nx,ny,ch));
        GPU(cufftExecR2C(fwd.handle,plane.data,data.data)); GPU_LAUNCH(spectrum_product<<<(freq+255)/256,256>>>(data.data,flt.data,freq));
        GPU(cufftExecC2R(bwd.handle,data.data,plane.data));
        GPU_LAUNCH(mix_channel<<<(sz+255)/256,256>>>(img.data,plane.data,w,h,nx,ch,float(s.psf),1.f/area));
    }
    img.download(reinterpret_cast<V<float>*>(raw),sz); GPU(cudaMemGetInfo(&cur,&cap)); return allocation_mib(avail,cur);
}
template<class F> int guarded(F work) {
    try { return work(); } catch(const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}
extern "C" int kerr_render(const Settings *s,const int *devices,int nDevices,const void *sky,int sw,int sh,float *img,RenderReport *rep,int verb) {
    return guarded([&] { *rep=render(*s,devices,nDevices,sky,sw,sh,img,verb); return 0; });
}
extern "C" int kerr_sampling_map(const Settings *s,const int *devices,int nDevices,unsigned *map,RenderReport *rep) {
    return guarded([&] { std::vector<float> rgb(size_t(s->width)*s->height*3);
        *rep=render(*s,devices,nDevices,nullptr,0,0,rgb.data(),true,{},map); return 0; });
}
extern "C" int kerr_render_crop(const Settings *s,const int *devices,int nDevices,const void *sky,int sw,int sh,float *img,RenderReport *rep,int x,int y,int w,int h) {
    return guarded([&] {
        if(x<0 || y<0 || w<1 || h<1 || x+w>s->width || y+h>s->height) throw std::runtime_error("crop outside native canvas");
        *rep=render(*s,devices,nDevices,sky,sw,sh,img,false,{x,y,w,h}); return 0;
    });
}
extern "C" int kerr_physics(const Settings *s,int dev) { return guarded([&] { return !physics_tests(*s,dev); }); }
extern "C" int kerr_optics(const Settings *s,int dev,float *img,double *pk) { return guarded([&] { *pk=optics(*s,dev,img); return 0; }); }
extern "C" size_t kerr_settings_size() { return sizeof(Settings); }
extern "C" int kerr_benchmark(const Settings *defaults,const int *devices) {
    return guarded([&] {
        Settings s=*defaults; s.width=3840; s.height=2160; s.sppMin=s.sppMax=1; s.opening=0; s.skyScale=0; s.turbulence=.3; s.octaves=3;
        size_t n=size_t(s.width)*s.height*3; std::vector<float> one(n),two(n);
        auto single=render(s,devices,1,nullptr,0,0,one.data(),false), dual=render(s,devices,2,nullptr,0,0,two.data(),false);
        double sq=0; for(size_t j=0;j<n;++j) { double d=one[j]-two[j]; sq+=d*d; }
        double rms=sqrt(sq/n), ratio=dual.seconds/single.seconds;
        bool ok=rms==0 && ratio<=.55 && !single.counters[unresolved] && !dual.counters[unresolved];
        printf("4K CUDA benchmark: one GPU %.3fs, two GPUs %.3fs, ratio %.2f%%, RGB RMSE %.9g [%s]\n",
               single.seconds,dual.seconds,100*ratio,rms,ok?"PASS":"FAIL");
        fflush(stdout); return !ok;
    });
}
