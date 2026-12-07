#include "gpu_methods.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace { thread_local const char* last_selection = "none"; }
extern "C" const char* ozaki_interval_last_selection() { return last_selection; }

// R and A^T are array-of-rows on the host. Each output consists of lower then upper.
extern "C" int ozaki_interval(int n,const double* rowsR,const double* colsA,double* outlohi) {
    last_selection = "none";
    if (n<=0 || !rowsR || !colsA || !outlohi) return 1;
    try {
        auto policy=ozbench::Method::automatic;
        const char* name=std::getenv("OZAKI_INTERVAL_POLICY");
        if(name && std::strcmp(name,"auto")) {
            if(!std::strcmp(name,"global")) policy=ozbench::Method::global;
            else if(!std::strcmp(name,"group8")) policy=ozbench::Method::group8;
            else throw std::invalid_argument("unknown OZAKI_INTERVAL_POLICY");
        }
        const auto entries=static_cast<std::size_t>(n)*n;
        ozbench::detail::Buffer<double> r,at,out;
        r.reserve(entries);at.reserve(entries);out.reserve(2*entries);
        ozbench::detail::cuda_check(cudaMemcpy(r.value,rowsR,entries*sizeof(double),cudaMemcpyHostToDevice),"upload R");
        ozbench::detail::cuda_check(cudaMemcpy(at.value,colsA,entries*sizeof(double),cudaMemcpyHostToDevice),"upload A^T");
        ozbench::GpuMethods gemm(n,n,n);
        gemm.run(policy,r.value,at.value,out.value);
        ozbench::detail::cuda_check(cudaMemcpy(outlohi,out.value,2*entries*sizeof(double),cudaMemcpyDeviceToHost),"download enclosure");
        last_selection=gemm.selected()==ozbench::Method::global ? "global" : "group8";
    } catch(const std::exception& e) {
        std::fprintf(stderr,"ozaki_interval: %s\n",e.what());
        return 2;
    }
    return 0;
}
