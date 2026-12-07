#include "gpu_methods.cuh"
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

using ozbench::detail::Buffer;
using ozbench::detail::cuda_check;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;

void bench(const fs::path& operands, int repeats) {
    std::ifstream in(operands,std::ios::binary);
    auto expected_path=operands;
    expected_path.replace_extension(".endpoints");
    std::ifstream truth(expected_path,std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    truth.exceptions(std::ios::badbit|std::ios::failbit);
    std::array<std::uint32_t,3> dims{};
    in.read(reinterpret_cast<char*>(dims.data()),sizeof(dims));
    const int m=dims[0],n=dims[1],k=dims[2];
    if(m<=0||n<=0||k<=0||m!=n) throw std::invalid_argument("square residual needed");
    const std::size_t size=static_cast<std::size_t>(m)*n;
    std::vector<double> a(static_cast<std::size_t>(m)*k), bt(static_cast<std::size_t>(n)*k);
    std::vector<std::uint64_t> endpoint(2*size),actual(2*size);
    in.read(reinterpret_cast<char*>(a.data()),a.size()*8);
    in.read(reinterpret_cast<char*>(bt.data()),bt.size()*8);
    truth.read(reinterpret_cast<char*>(endpoint.data()),endpoint.size()*8);
    Buffer<double> da,db,dc;da.reserve(a.size());db.reserve(bt.size());dc.reserve(2*size);
    cuda_check(cudaMemcpy(da.value,a.data(),a.size()*8,cudaMemcpyHostToDevice),"upload R");
    cuda_check(cudaMemcpy(db.value,bt.data(),bt.size()*8,cudaMemcpyHostToDevice),"upload transposed A");
    ozbench::GpuMethods gemm(m,n,k);
    std::array<ozbench::Method,3> order={ozbench::Method::global,ozbench::Method::group8,ozbench::Method::automatic};
    std::mt19937 rng(49243);
    for(int rep=0;rep<repeats;++rep) {
        std::shuffle(order.begin(),order.end(),rng);
        for(auto mode:order) {
            gemm.run(mode,da.value,db.value,dc.value);
            cuda_check(cudaMemset(dc.value,0xff,2*size*sizeof(double)),"sentinel");
            cuda_check(cudaDeviceSynchronize(),"prewarm");
            const auto begin=Clock::now();
            gemm.run(mode,da.value,db.value,dc.value);
            cuda_check(cudaDeviceSynchronize(),"finish");
            const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
            cuda_check(cudaMemcpy(actual.data(),dc.value,actual.size()*8,cudaMemcpyDeviceToHost),"check endpoints");
            std::size_t diffs=0,low=0,high=0;
            for(std::size_t i=0;i<actual.size();++i) if(actual[i]!=endpoint[i]) {
                if(!diffs) std::cerr<<operands<<" first difference "<<i<<" expected "<<std::hex<<endpoint[i]<<" got "<<actual[i]<<std::dec<<'\n';
                ++diffs;(i%2?high:low)++;
            }
            const char* name=mode==ozbench::Method::automatic?"auto":mode==ozbench::Method::global?"global":"group8";
            std::cout<<operands.stem().string()<<','<<m<<','<<n<<','<<k<<','<<rep<<','<<name<<','
                     <<(gemm.selected()==ozbench::Method::global?"global":"group8")<<','<<std::fixed<<std::setprecision(6)
                     <<ms<<','<<2*size<<','<<low<<','<<high<<','<<gemm.fallback_rectangles()<<'\n';
            if(diffs) throw std::runtime_error("directed endpoint mismatch");
        }
    }
}
int main(int argc,char** argv) {
    try {
        if(argc<3) throw std::invalid_argument("usage: directed repeats file.operands ...");
        const int repeats=std::stoi(argv[1]);
        if(repeats<=0) throw std::invalid_argument("invalid repeats");
        std::cout<<"case,m,n,k,rep,method,selected,ms,endpoints,lower_mismatches,upper_mismatches,fallback_rectangles\n";
        for(int i=2;i<argc;++i) bench(argv[i],repeats);
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
