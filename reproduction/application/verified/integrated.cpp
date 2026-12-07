#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <linsys.hpp>
#include <imatrix.hpp>

using namespace cxsc;
using Clock=std::chrono::steady_clock;
using GpuCall=int(*)(int,const double*,const double*,double*);
static bool gpu_mode=false;
static GpuCall gpu_call=nullptr;
static Clock::time_point stage_start;
static double stage_ms;
static unsigned certificate_calls;
void begin_certificate_timing(){++certificate_calls;stage_start=Clock::now();}
void end_certificate_timing(){stage_ms=std::chrono::duration<double,std::milli>(Clock::now()-stage_start).count();}
bool fill_on_gpu(const rmatrix& r,const rmatrix& a,imatrix& c,int n) {
    if(!gpu_mode) return false;
    std::vector<double> rr(std::size_t(n)*n),ac(rr.size()),out(rr.size()*2);
    for(int i=0;i<n;++i) for(int h=0;h<n;++h) rr[std::size_t(i)*n+h]=_double(r[i+1][h+1]);
    for(int j=0;j<n;++j) for(int h=0;h<n;++h) ac[std::size_t(j)*n+h]=_double(a[h+1][j+1]);
    if(gpu_call(n,rr.data(),ac.data(),out.data())!=0) throw std::runtime_error("GPU certificate backend failed");
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
        const auto ix=2*(std::size_t(i)*n+j);
        if (!(out[ix]<=out[ix+1])) throw std::runtime_error("invalid interval");
        c[i+1][j+1]=interval(out[ix],out[ix+1]);
    }
    return true;
}
static std::uint64_t bits(double value) {
    std::uint64_t u;
    std::memcpy(&u,&value,sizeof(u));
    return u;
}
int main(int argc,char** argv) {
    if(argc!=6 && (argc!=7 || std::string(argv[6])!="--policies")) {std::cerr<<"usage: integrated libgpu.so matrix.txt case reps seed [--policies]\n";return 1;}
    const bool policies=argc==7;
    auto* mod=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!mod) {std::cerr<<dlerror()<<'\n';return 1;}
    gpu_call=reinterpret_cast<GpuCall>(dlsym(mod,"ozaki_interval"));
    if(!gpu_call) return 1;
    auto last_selection=reinterpret_cast<const char*(*)()>(dlsym(mod,"ozaki_interval_last_selection"));
    if(policies && !last_selection) throw std::runtime_error("backend does not report selected policy");
    std::ifstream in(argv[2]);int n,m;if(!(in>>n>>m) || n!=m || n<1 || n>3000) return 1;
    rmatrix a(n,n);
    for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) {double v;if(!(in>>v)) return 1;a[i][j]=v;}
    rvector b(n);b=0.;b[1]=1.;
    const int reps=std::stoi(argv[4]);
    const auto seed=static_cast<unsigned>(std::stoul(argv[5]));
    std::mt19937 rng(seed);
    std::vector<std::uint64_t> expected;
    std::cout<<"case,rep,order,backend,solve_ms,certificate_ms,public_return_code,certificate_calls,solution_endpoints,solution_endpoint_differences,selected\n";
    for(int rep=-1;rep<reps;++rep) {
        std::vector<int> methods={0,1};
        if(policies) {
            methods = rep<0 ? std::vector<int>{0,1,2,3} : std::vector<int>{1,2,3};
            if(rep>=0) std::shuffle(methods.begin(),methods.end(),rng);
        } else if(rep>=0 && (rng()&1)) std::reverse(methods.begin(),methods.end());
        int ordinal=0;
        for(int method:methods) {
            gpu_mode=method!=0;
            const char* policy=method==2?"group8":(method==3?"auto":(policies?"global":"auto"));
            if(gpu_mode && setenv("OZAKI_INTERVAL_POLICY",policy,1)!=0) return 1;
            ivector solution(n);int err=-1;certificate_calls=0;
            const auto t=Clock::now();
            LinSolve(a,b,solution,err);
            const double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
            if(err!=0 || certificate_calls!=1) throw std::runtime_error("official solver verification failed");
            std::vector<std::uint64_t> observed;
            for(int i=1;i<=n;++i) {
                observed.push_back(bits(_double(Inf(solution[i]))));
                observed.push_back(bits(_double(Sup(solution[i]))));
            }
            if(expected.empty()) expected=observed;
            int wrong=0;
            for(std::size_t i=0;i<expected.size();++i) wrong+=expected[i]!=observed[i];
            std::cout<<argv[3]<<','<<rep<<','<<ordinal++<<','<<(method?(policies?policy:"gpu"):"cpu")<<','
                     <<std::fixed<<std::setprecision(6)<<ms<<','<<stage_ms<<','<<err<<','<<certificate_calls
                     <<','<<observed.size()<<','<<wrong<<','<<(gpu_mode && last_selection?last_selection():"na")<<std::endl;
            if(wrong) throw std::runtime_error("solution endpoints differ");
        }
    }
}
