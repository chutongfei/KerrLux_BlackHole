#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>
#if !defined(HD) && defined(__CUDACC__)
#define HD __host__ __device__
#elif !defined(HD)
#define HD inline
#endif
namespace kerrlux {
constexpr double kPi=3.14159265358979323846;
HD double sq(double x) { return x*x; }
HD double vmax(double x,double y,double z) { return fmax(x,fmax(y,z)); }
struct RFResult { double val{},truncation{}; bool certified{}; };
HD RFResult carlson_rf20(double x,double y,double z) {
    if (fmin(x,fmin(y,z))<0 || !(fmin(x+y,fmin(y+z,z+x))>0)) return {};
    double mean=(x+y+z)/3, d[]={mean-x,mean-y,mean-z};
    for (int i=0;i<20;++i) {
        double a=sqrt(x),b=sqrt(y),c=sqrt(z), l=a*b+(a+b)*c;
        x=.25*(x+l); y=.25*(y+l); z=.25*(z+l);
    }
    mean=(x+y+z)/3;
    double X=ldexp(d[0]/mean,-40),Y=ldexp(d[1]/mean,-40),Z=-X-Y;
    double rho=vmax(fabs(X),fabs(Y),fabs(Z)), E2=X*Y-Z*Z,E3=X*Y*Z,scale=1/sqrt(mean);
    return {scale*(1-.1*E2+E3/14+E2*E2/24-3*E2*E3/44),scale*pow(rho,6)/(1-rho),rho<1e-3};
}
HD double agm_K(double m) {
    double a=1,b=sqrt(1-m);
    for(int i=0;i<14;++i) { double next=.5*(a+b); b=sqrt(a*b); a=next; }
    return .5*kPi/a;
}
struct SubringOffsetSample { int order{}; double logDelta{},kappa{}; std::complex<double> dz{}; bool ok{}; std::complex<double> center{}; };
inline bool solve_ring_offset_order(double a,double r,double ro,double rs,double theta,const double beta[3],int n,SubringOffsetSample &out) {
    double D0=r*r-2*r+a*a,b=r-1, K=4*r*r*D0/(b*b), L=(-r*r*r+3*r*r-a*a*(r+1))/(a*b);
    double A=4*r*(b+(1-a*a)/(b*b)),mu=cos(theta),kap=0;
    auto polar=[&](double k,double &target) {
        double eta=K+k-sq(L-a),D=a*a-eta-L*L,h=hypot(D,2*a*sqrt(eta))-D;
        double z=2*eta/h, m=-2*a*a*z/h, f=sqrt(2/h), s=mu/sqrt(z);
        target=4*n*f*agm_K(m);
        if (fabs(s)>=1) return false;
        auto rf=carlson_rf20((1-fabs(s))*(1+fabs(s)),1-m*s*s,1);
        target+=f*s*rf.val; return rf.certified; };
    auto equation=[&](double y) {
        double d=exp(y),W=(d*d+4*r*d+A)/(D0+2*b*d+d*d);
        kap=d*d*W;
        double q2=4*r+d,q1=W*(D0+2*b*d),q0=d*W*D0,u=-q0/q1;
        for (int j=0;j<8;++j) u-=((u+q2)*u*u+q1*u+q0)/((3*u+2*q2)*u+q1);
        double B=q2+u,C=-q0/u,disc=B*B-4*C;
        if (disc<=0) return double(NAN);
        double u1=-.5*(B+sqrt(disc)),u2=C/u1;
        auto leg=[&](double U) {
            double denom=(d-u1)*(U-u),s2=(u-u1)*(U-d)/denom;
            auto rf=carlson_rf20((d-u)*(U-u1)/denom,(d-u)*(U-u2)/((d-u2)*(U-u)),1);
            return rf.certified ? 2*sqrt(s2/((d-u2)*(u-u1)))*rf.val : double(NAN);
        };
        double target;
        return u1<u2 && u2<u && u<0 && polar(kap,target) ? leg(ro-r)+leg(rs-r)-target : double(NAN);
    };
    double target;
    if (!polar(0.,target)) return false;
    double y=-.5*sqrt(A)*target;
    for (int j=0;j<10;++j) {
        double value=equation(y),slope=(equation(y+1e-6)-equation(y-1e-6))/2e-6;
        if (!std::isfinite(value) || !(fabs(slope)>1e-14)) return false;
        double step=value/slope; y-=step;
        if (fabs(step)<1e-14) break;
    }
    double residual=equation(y),st=sin(theta),S=ro*ro+a*a*mu*mu,D=ro*ro-2*ro+a*a;
    double g=sq(ro*ro+a*a)-a*a*D*st*st, nu=sqrt(g/(S*D))*(1-2*a*ro*L/g);
    double nphi=fabs(st)<1e-15 ? 0 : L/(nu*sqrt(g/S)*st), cf=1/(S*nu*nu);
    double nr=sqrt((sq(ro*ro+a*a-a*L)-D*K)/(S*D))/nu,nth=-sqrt(fmax(0.,1-nr*nr-nphi*nphi));
    double p[3]{nth,nphi,nr},d[3]{kap*cf/(nth-sqrt(nth*nth+kap*cf)),0,-kap*cf/(nr+sqrt(nr*nr-kap*cf))};
    double b2=sq(beta[0])+sq(beta[1])+sq(beta[2]), gamma=1/sqrt(1-b2),fac=gamma*gamma/(1+gamma),bp=0,bd=0;
    for (int i=0;i<3;++i) { bp+=beta[i]*p[i]; bd+=beta[i]*d[i]; }
    double den=gamma*(1-bp),diff=-gamma*bd;
    for (int i=0;i<3;++i) { p[i]=(p[i]+(fac*bp-gamma)*beta[i])/den; d[i]=(d[i]+fac*bd*beta[i]-p[i]*diff)/(den+diff); }
    auto dz=(std::complex<double>(d[0],d[1])*(1+p[2])-std::complex<double>(p[0],p[1])*d[2])/((1+p[2])*(1+p[2]+d[2]));
    out={n,y,kap,dz,fabs(residual)<1e-10 && std::isfinite(std::abs(dz)),std::complex<double>(p[0],p[1])/(1+p[2])}; return out.ok;
}
inline double estimate_5image_offset(const std::complex<double> dz[5]) {
    auto chi=[&](int i) { return (((dz[i]-dz[i+1])*(dz[i+2]-dz[i+3]))/((dz[i]-dz[i+2])*(dz[i+1]-dz[i+3]))).real(); };
    auto q=[](double c) { return 2*c/(1-2*c+sqrt(1-4*c)); };
    double c=chi(0),r=q(c); return -log(q((chi(1)-r*c)/(1-r)));
}
struct Interval {
    double lo,hi; Interval(double x=0):lo(x),hi(x) {}
    Interval(double a,double b):lo(a),hi(b) {} };
inline Interval operator+(Interval a,Interval b) { return {nextafter(a.lo+b.lo,-INFINITY),nextafter(a.hi+b.hi,INFINITY)}; }
inline Interval operator*(Interval a,Interval b) {
    double p[]{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    return {nextafter(*std::min_element(p,p+4),-INFINITY),nextafter(*std::max_element(p,p+4),INFINITY)};
}
struct SonicModel { double a{},ell{},rs{},cstar{},hs{},K{},J2{},B2{},C[4][9]{}; bool valid{}; };
inline SonicModel make_sonic_model(double a,double ell,double rs) {
    SonicModel m{a,ell,rs};
    double delta=rs*rs-2*rs+a*a,D=rs*rs+a*a-ell*ell+2*sq(a-ell)/rs;
    if (!(fabs(a)<1 && rs>1 && delta>0 && D>0)) return m;
    m.cstar=1-delta*(2*rs-2*sq((a-ell)/rs))/((2*rs-2)*D);
    if (!(m.cstar>0 && m.cstar<1./3)) return m;
    m.hs=1/(1-3*m.cstar); m.K=m.hs-1; m.J2=m.cstar*delta/(1-m.cstar); m.B2=sq(m.hs)*delta/(D*(1-m.cstar));
    double p[4][9]{},h[]{1,2*m.K,sq(m.K)},rad[]{a*a,-2,1};
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) p[i+1][j+6]=rad[i]*h[j];
    for (int j=0;j<3;++j) p[1][j]=m.J2*h[j];
    p[0][6]=-2*m.B2*sq(a-ell); p[1][6]-=m.B2*(a*a-ell*ell); p[3][6]-=m.B2;
    for (int n=0;n<3;++n) for (int i=2;i>=n;--i) for (int j=0;j<=8;++j) p[i][j]+=rs*p[i+1][j];
    for (int n=0;n<8;++n) for (int j=7;j>=n;--j) for (int i=0;i<=3;++i) p[i][j]+=p[i][j+1];
    for (int i=0;i<=3;++i) for (int j=0;j<=8;++j) m.C[i][j]=i+j>=2?p[i][j]:0;
    m.valid=m.C[0][2]>0 && m.C[2][0]<0 && m.C[1][1]>0; return m;
}
template<class T> inline T sonic_poly(const SonicModel &m,double d,T z,int dz=0,int dd=0) {
    T sum=0;
    for (int j=8;j>=dz;--j) {
        T c=0;
        for (int i=3;i>=0;--i) if (i+j>=2+dd) c=c*T(d)+T(m.C[i][j])*T(dd?i+j-2:1);
        for (int i=0;i<j-2-dd;++i) c=c*T(d);
        sum=sum*z+c*T(dz?j:1);
    }
    return sum;
}
struct SonicEval { double z{},zp{},rho{},ur{},eulerRes{},certBound{}; bool certified{}; };
inline SonicEval eval_sonic_offset(const SonicModel &m,double d) {
    if (!m.valid) return {};
    double r=m.rs+d,a=m.a,ell=m.ell,delta=r*r-2*r+a*a,D=r*r+a*a-sq(ell)+2*sq(a-ell)/r;
    if (!(r>1 && delta>0 && D>0 && r*r+a*a+2*a*(a-ell)/r>0)) return {};
    double z=-2*m.C[2][0]/(m.C[1][1]+sqrt(sq(m.C[1][1])-4*m.C[0][2]*m.C[2][0]));
    if (fabs(d)>.025) {
        auto midpoint=[](auto f,double lo,double hi,bool up) {
            for (int i=0;i<62;++i) { double x=.5*(lo+hi); if ((f(x)>0)==up) hi=x; else lo=x; }
            return .5*(lo+hi); };
        auto f=[&](double x) { return sq(1+m.K*x)*(delta+m.J2/pow(x,6))-m.B2*D; };
        auto crit=[&](double x) { return delta*m.K*pow(x,7)-m.J2*(3+2*m.K*x); };
        double max=2.; while (max<1e6 && crit(max)<0) max*=2;
        double min=midpoint(crit,0.,max,true);
        if (f(min)>0) return {};
        while (max<1e6 && f(max)<=0) max*=2;
        z=((d<0?midpoint(f,0.,min,false):midpoint(f,min,max,true))-1)/d;
    }
    for (int i=0;i<8;++i) { double slope=sonic_poly(m,d,z,1); if (!slope) return {}; z-=sonic_poly(m,d,z)/slope; }
    double x=1+d*z, g=sonic_poly(m,d,z),slope=sonic_poly(m,d,z,1);
    if (!(x>0 && std::isfinite(slope) && slope!=0)) return {};
    double radius=fmax(2e-11,16*fabs(g/slope)), l=nextafter(z-radius,-INFINITY),h=nextafter(z+radius,INFINITY);
    Interval box(l,h),poly=sonic_poly(m,d,box,1),left=sonic_poly(m,d,Interval(l)),right=sonic_poly(m,d,Interval(h));
    bool bracket=poly.lo>0 && left.hi<0 && right.lo>0;
    double rho=x*x*x;
    return {z,-sonic_poly(m,d,z,0,1)/slope,rho,-sqrt(m.J2)/(r*rho),fabs(g),radius,bracket && (Interval(1)+Interval(d)*box).lo>0};
}
inline SonicEval eval_sonic_point(const SonicModel &m,double r) { return eval_sonic_offset(m,r-m.rs); }
struct ReturningSolution {
    std::vector<double> rGrid,H,F,T_ratio,surfaceFlux;
    double qNorm{},ringWorkResidual{},certF{}; bool certified{}; };
inline ReturningSolution solve_killing_returning_operator(double a,double rIn,double rOut,double alpha,int n=16,int nmu=16,int nphi=48,
                                                         double (*surface_seed)(double,double,double)=nullptr) {
    ReturningSolution s;
    if (!(fabs(a)<1 && rIn>1+sqrt(1-a*a) && rOut>rIn && alpha>=0 && alpha<=1 && n>=2 && nmu>0 && nphi>0)) return s;
    s.rGrid.resize(n); s.H.resize(n); s.surfaceFlux.resize(n); s.T_ratio.resize(n);
    std::vector<double> area(n),ut(n),omega(n),ef(n),lf(n),T(n*n,0),KE(T),KL(T);
    double l0=log(rIn),step=log(rOut/rIn)/(n-1),uh=1/(1+sqrt(1-a*a));
    for (int i=0;i<n;++i) {
        double r=s.rGrid[i]=exp(l0+i*step),w=omega[i]=1/(pow(r,1.5)+a),gtt=2/r-1,gtp=-2*a/r,gpp=r*r+a*a-a*gtp;
        double norm=-(gtt+(2*gtp+w*gpp)*w);
        if (!(norm>0)) return s;
        ut[i]=1/sqrt(norm); ef[i]=-(gtt+w*gtp)*ut[i]; lf[i]=(gtp+w*gpp)*ut[i];
        area[i]=.5*r*r*(exp(i==n-1?0:step)-exp(i==0?0:-step));
        s.H[i]=area[i]*(surface_seed?surface_seed(r,a,rIn):pow(r/rIn,-2.5));
    }
    auto edge=[](double x) { x=std::clamp(x,0.,1.); return x*x*x*(10-15*x+6*x*x); };
    if (alpha>0) for (int j=0;j<n;++j) {
        double r=s.rGrid[j],delta=sqrt(r*r-2*r+a*a), gtt=2/r-1,gtp=-2*a/r,gpp=r*r+a*a-a*gtp;
        for (int k=0;k<nmu;++k) for (int l=0;l<nphi;++l) {
            double mu=(k+.5)/nmu,az=2*kPi*(l+.5)/nphi,sw=sqrt(1-mu*mu),phi=sw*sin(az)/delta;
            double E=ef[j]-phi*(gtt*lf[j]+gtp*ef[j]),L=lf[j]+phi*(gtp*lf[j]+gpp*ef[j]),Q=sq(r*mu),K=Q+sq(L-a*E);
            double A=a*a*E-a*L,B=2*E*A-K,C=A*A-a*a*K,D=a*a*E*E-Q-L*L,disc=hypot(D,2*a*E*sqrt(Q));
            double m=D<0?2*a*a*E*E*Q/(disc*(disc-D)):(disc+D)/(2*disc);
            if (!(m>=0 && m<1)) continue;
            constexpr int steps=192;
            double h=2*agm_K(m)/(steps*sqrt(disc)),u=1/r,v=-sw*cos(az)*delta/r;
            auto accel=[&](double x){return x*(B+x*(3*K+2*C*x));};
            for (int k=0;k<steps && u>0 && u<uh;++k) {
                double a1=accel(u),v2=v+.5*h*a1,a2=accel(u+.5*h*v),v3=v+.5*h*a2,a3=accel(u+.5*h*v2);
                double a4=accel(u+h*v3); u+=(h/6)*(2*(v+v2+v3)+h*a3); v+=(h/6)*(a1+2*(a2+a3)+a4);
            }
            if (!(u>1/rOut && u<1/rIn)) continue;
            double pos=(-log(u)-l0)/step;
            int i=std::clamp(int(pos),0,n-2); double f=pos-i,w=2*mu/(nmu*nphi)*edge(pos/1.5)*edge((n-1-pos)/1.5);
            KE[i*n+j]+=w*(1-f)*E; KE[(i+1)*n+j]+=w*f*E;
            KL[i*n+j]+=w*(1-f)*L; KL[(i+1)*n+j]+=w*f*L;
        }
    }
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
        int p=i*n+j; T[p]=alpha*ut[i]*(KE[p]-omega[i]*KL[p]);
        if (!(T[p]>=0)) return s;
    }
    s.F=s.H; std::vector<double> M=T,weights(n,1);
    for (int i=0;i<n;++i) for (int j=0;j<n;++j) M[i*n+j]=(i==j)-M[i*n+j];
    for (int k=0;k<n;++k) {
        int pivot=k; for (int i=k+1;i<n;++i) if (fabs(M[i*n+k])>fabs(M[pivot*n+k])) pivot=i;
        for (int j=k;j<n;++j) std::swap(M[k*n+j],M[pivot*n+j]);
        std::swap(s.F[k],s.F[pivot]); std::swap(weights[k],weights[pivot]);
        for (int i=k+1;i<n;++i) {
            double f=M[i*n+k]/M[k*n+k]; for (int j=k+1;j<n;++j) M[i*n+j]-=f*M[k*n+j];
            s.F[i]-=f*s.F[k]; weights[i]-=f*weights[k];
        }
    }
    for (int i=n-1;i>=0;--i) {
        for (int j=i+1;j<n;++j) { s.F[i]-=M[i*n+j]*s.F[j]; weights[i]-=M[i*n+j]*weights[j]; }
        s.F[i]/=M[i*n+i]; weights[i]/=M[i*n+i];
    }
    for (int i=0;i<n;++i) {
        if (!(weights[i]>0 && s.F[i]>=0)) return s;
        double ae=0,al=0,heat=0,weighted=0; Interval residual=Interval(s.H[i])+Interval(-s.F[i]);
        for (int j=0;j<n;++j) {
            int p=i*n+j; ae+=alpha*KE[p]*s.F[j]; al+=alpha*KL[p]*s.F[j]; heat+=T[p]*s.F[j];
            weighted=nextafter(weighted+nextafter(T[p]*weights[j],INFINITY),INFINITY);
            residual=residual+Interval(T[p])*Interval(s.F[j]);
        }
        s.qNorm=fmax(s.qNorm,nextafter(weighted/weights[i],INFINITY));
        s.certF=fmax(s.certF,nextafter(fmax(fabs(residual.lo),fabs(residual.hi))/weights[i],INFINITY));
        s.ringWorkResidual=fmax(s.ringWorkResidual,fabs((ae-ef[i]*s.F[i])-omega[i]*(al-lf[i]*s.F[i])-(heat-s.F[i])/ut[i]));
        s.T_ratio[i]=s.H[i]>0?pow(s.F[i]/s.H[i],.25):1; s.surfaceFlux[i]=s.F[i]/area[i];
    }
    s.certified=s.qNorm<1; s.certF=s.certified?nextafter(s.certF/nextafter(1-s.qNorm,-INFINITY),INFINITY):INFINITY; return s;
}
struct ExteriorJumpResult { double x[3]{},p[3]{},dtRetarded{},cauchyBound{}; bool accepted{}; };
HD ExteriorJumpResult try_exterior_jump(const double x[3],const double p[3],double pt,double a,double target) {
    ExteriorJumpResult out{};
    double A=a*a,q=sq(x[0])+sq(x[1])+sq(x[2])-A,S=hypot(q,2*a*x[2]),r2=.5*(q+S),r=sqrt(r2),E=-pt;
    if (!(r>=28 && target>r && E>0)) return out;
    double v[3]{p[0]/E,p[1]/E,p[2]/E},L=x[0]*v[1]-x[1]*v[0],f=2*r/S;
    double n[3]{(r*x[0]-a*x[1])/(r2+A),(r*x[1]+a*x[0])/(r2+A),x[2]/r};
    double c=f*(-1+n[0]*v[0]+n[1]*v[1]+n[2]*v[2]);
    for (int j=0;j<3;++j) v[j]-=c*n[j];
    double vk[3]{x[1]*p[2]/E-x[2]*p[1]/E,x[2]*p[0]/E-x[0]*p[2]/E,L-a},vt=-a*p[2]/E;
    double K=sq(vk[0])+sq(vk[1])+sq(vk[2])-vt*vt+f*sq(n[0]*vk[0]+n[1]*vk[1]+n[2]*vk[2]-vt);
    double P0=A-a*L,B=2*P0-K,C=P0*P0-A*K,ang=K+2*a*L-A;
    double radial=r*(x[0]*v[0]+x[1]*v[1])+(r2+A)*n[2]*v[2],sign=copysign(1.,radial);
    double u0=1/r,u1=1/target,pad=1.8*u0,ell=u0-u1;
    auto W=[&](double u){return 1+u*u*(B+u*(2*K+C*u));}; auto D=[&](double u){return 1+u*(-2+A*u);};
    double eta=sq(pad)*(fabs(B)+pad*(2*K+pad*fabs(C)));
    if (!(K>=0 && eta<.85 && fabs(fabs(radial)/r2-sqrt(W(u0)))<2e-8)) return out;
    double s0=sqrt(1-eta),p0=1-fabs(P0)*sq(pad)+s0,d0=1-2*pad-A*sq(pad);
    if (!(p0>.15 && d0>.15)) return out;
    const double gx[]{.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,.755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
    const double gw[]{.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,.1246289712555339,.09515851168249278,.06225352393864789,.02715245941175409};
    auto ratio=[&](double u,double w){double P=1+P0*u*u; return sign>0?K*u*u/(P+w):(P+w)/D(u);};
    double T=0,alpha=0,delay=sign<0?4*log(target/r):0;
    for (int i=0;i<8;++i) for (int j=-1;j<=1;j+=2) {
        double u=.5*(u0+u1+j*ell*gx[i]),w=sqrt(W(u)),p=1+P0*u*u,weight=.5*ell*gw[i];
        T+=weight/w; alpha+=weight*a*(ratio(u,w)-1)/w;
        delay+=weight*((-(B+u*(2*K+C*u))/(1+w)+2*K*u/(p+w))/w+(sign<0?4*(2-A*u)/D(u):0));
    }
    double a0=a*(ratio(u0,sqrt(W(u0)))-1),in[3]{
        (S*(r*v[0]-a*v[1])+radial*(x[0]-2*r*n[0]))/(r2+A)+a0*n[1],
        (S*(r*v[1]+a*v[0])+radial*(x[1]-2*r*n[1]))/(r2+A)-a0*n[0],(S*v[2]-radial*n[2])/r};
    double force=2*(fabs(ang)+9*A),jac=fabs(ang)+25*A,V=vmax(fabs(in[0]),fabs(in[1]),fabs(in[2]));
    double R=fmin(.70/fmax(V,1e-12),sqrt(.56/fmax(force,1e-12))),t=T/R;
    constexpr int N=18;
    double tail=2*pow(t,N)*(N+1)/(R*sq(1-t)),radBound=ell*pow(ell/(pad-u0),32)*8.387276125592904e-20/s0;
    if (!(t<1 && .5*R*R*jac<1 && tail<2e-9 && radBound*(1+fabs(ang)+K)<1e-11)) return out;
    double coeff[3][N+1]{},zz[2*N+1]{},tau=sign*T;
    for (int i=0;i<3;++i) { coeff[i][0]=n[i]; coeff[i][1]=in[i]*tau; }
    for (int j=0;j<N-1;++j) {
        for (int k=0;k<=j;++k) zz[j]+=coeff[2][k]*coeff[2][j-k];
        for (int i=0;i<3;++i) {
            double s=0; for (int k=0;k<=j;++k) s+=zz[k]*coeff[i][j-k];
            coeff[i][j+2]=tau*tau*((i==2?A:0)*coeff[i][j]-ang*coeff[i][j]-2*A*s)/((j+1)*(j+2));
        }
    }
    double nz2=0,der[3]{};
    for (int i=0;i<=N;++i) for (int j=0;j<=N;++j) nz2+=coeff[2][i]*coeff[2][j]/(i+j+1);
    for (int i=0;i<3;++i) { n[i]=0; for(int j=0;j<=N;++j){n[i]+=coeff[i][j]; der[i]+=j*coeff[i][j];} der[i]/=tau; }
    double ca=cos(sign*alpha),sa=sin(sign*alpha),w=sqrt(W(u1)),a1=a*(ratio(u1,w)-1);
    der[0]-=a1*n[1]; der[1]+=a1*n[0];
    auto rotate=[&](double *b){ double u=b[0]; b[0]=ca*u-sa*b[1]; b[1]=sa*u+ca*b[1]; };
    rotate(n); rotate(der);
    out.x[0]=target*n[0]+a*n[1]; out.x[1]=target*n[1]-a*n[0]; out.x[2]=target*n[2];
    S=target*target+A*sq(n[2]); radial=sign*sq(target)*w;
    double dx[]{radial*n[0]+target*der[0]+a*der[1],radial*n[1]+target*der[1]-a*der[0],radial*n[2]+target*der[2]};
    double dt=S+2*target*ratio(u1,w),lower=2*target*(n[0]*dx[0]+n[1]*dx[1]+n[2]*dx[2]-dt)/S;
    for (int i=0;i<3;++i) out.p[i]=E*(dx[i]+n[i]*lower)/S;
    out.dtRetarded=delay+A*T*nz2; out.cauchyBound=tail+radBound*(1+fabs(ang)+K); out.accepted=true; return out;
}
struct PolarizationScreen { double eObs[4]{},K{}; bool valid{}; };
HD PolarizationScreen recover_evpa_preconditioned(const double x[3],const double p[3],double pt,double a,const double u[4],double k1,double k2) {
    PolarizationScreen out{};
    double A=a*a,q=sq(x[0])+sq(x[1])+sq(x[2])-A,S=hypot(q,2*a*x[2]),r2=.5*(q+S),r=sqrt(r2),f=2*r/S;
    double l[3]{(r*x[0]-a*x[1])/(r2+A),(r*x[1]+a*x[0])/(r2+A),x[2]/r};
    double L=pt+l[0]*p[0]+l[1]*p[1]+l[2]*p[2],c=f*L, k[]{-pt-c,p[0]-c*l[0],p[1]-c*l[1],p[2]-c*l[2]};
    auto dot=[&](const double *u,const double *v) {
        auto n=[&](const double *c){ return l[0]*c[1]+l[1]*c[2]+l[2]*c[3]-c[0]; };
        return u[1]*v[1]+u[2]*v[2]+u[3]*v[3]-u[0]*v[0]+f*n(u)*n(v); };
    double v[]{-a*p[2],x[1]*p[2]-x[2]*p[1],x[2]*p[0]-x[0]*p[2],x[0]*p[1]-x[1]*p[0]+a*pt};
    double z[]{p[0]+pt*l[0],p[1]+pt*l[1],p[2]+pt*l[2]},K=dot(v,v),kn=sq(k[0])+sq(k[1])+sq(k[2])+sq(k[3]),omega=-dot(u,k);
    if (!(omega>0 && K>128*0x1p-53*(r2+A)*kn)) return out;
    double b[]{r*L*(1-f)-a*(l[0]*p[1]-l[1]*p[0]),r*z[0]+a*z[1]+r*c*l[0],r*z[1]-a*z[0]+r*c*l[1],r*(z[2]+c*l[2])};
    double s=f*(b[0]+l[0]*b[1]+l[1]*b[2]+l[2]*b[3]);
    double w[]{-b[0]-s,b[1]-s*l[0],b[2]-s*l[1],b[3]-s*l[2]},uv=dot(u,v)/omega,uw=dot(u,w)/omega;
    for (int i=0;i<4;++i) out.eObs[i]=(k2*(v[i]+uv*k[i])-k1*(w[i]+uw*k[i]))/K;
    out.K=K; out.valid=true; return out; }
}
