#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <cstdint>
#include <cmath>
#include <linsys.hpp>
#include <imatrix.hpp>

using namespace cxsc;
static std::string prefix;
static int observations=0;
template<class T> static void put(std::ostream& out, T x) {out.write(reinterpret_cast<const char*>(&x),sizeof(T));}
void observe_verification(const rmatrix& r,const rmatrix& a,const imatrix& cert,int n) {
    ++observations;
    std::ofstream out(prefix+".operands",std::ios::binary), enclosed(prefix+".endpoints",std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    enclosed.exceptions(std::ios::badbit|std::ios::failbit);
    for(int d=0;d<3;++d) put(out,(std::uint32_t)n);
    for(int i=1;i<=n;++i) for(int k=1;k<=n;++k) put(out,_double(r[i][k]));
    for(int j=1;j<=n;++j) for(int k=1;k<=n;++k) put(out,_double(a[k][j]));
    for(int i=1;i<=n;++i) for(int j=1;j<=n;++j){
        put(enclosed,_double(Inf(cert[i][j])));
        put(enclosed,_double(Sup(cert[i][j])));
    }
}
int main(int ac,char** av) {
    if(ac!=3) return 1;
    std::ifstream in(av[1]);int n,m;
    if(!(in>>n>>m) || n!=m || n<1 || n>3000) return 1;
    rmatrix a(n,n);
    for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) {
        double x; if(!(in>>x) || !std::isfinite(x)) return 1;
        a[i][j]=x;
    }
    rvector b(n);ivector x(n);
    b=0.0; b[1]=1.0;
    int err=-1;prefix=av[2];
    LinSolve(a,b,x,err);
    double max_width=0;
    if(err==0) for(int i=1;i<=n;++i)
        max_width=std::max(max_width,_double(Sup(x[i]))-_double(Inf(x[i])));
    std::cout<<prefix<<" n="<<n<<" lin_solve_error="<<err<<" observed_dense_certificates="<<observations
             <<" max_solution_interval_width="<<std::setprecision(12)<<max_width<<'\n';
    return err!=0 || observations!=1;
}
