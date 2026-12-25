// Whole-product consistency in addition to the independent CPU witnesses in each capture.
// Build with adaptive planning and Direct CRT enabled.
#include "gpu_methods.cuh"
#include <fstream>
#include <cstring>
#include <iostream>
#include <filesystem>

__global__ void compare_words(const double* actual, const double* reference,
                              std::size_t n, unsigned long long* wrong) {
    const std::size_t i = std::size_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i<n && __double_as_longlong(actual[i]) != __double_as_longlong(reference[i]))
        atomicAdd(wrong,1ull);
}

void check(const std::filesystem::path& input) {
    using ozbench::detail::Buffer;
    using ozbench::detail::cuda_check;
    using ozbench::Method;
    std::ifstream f(input,std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    int m,n,k,w;
    for (int* value : {&m,&n,&k,&w}) {
        f.read(reinterpret_cast<char*>(value),sizeof(int));
        if (*value<=0) throw std::invalid_argument("invalid input dimensions");
    }
    if (std::filesystem::file_size(input)!=16+(std::size_t(m)+n)*k*8+std::size_t(w)*16)
        throw std::invalid_argument("unexpected capture length");
    const auto size = std::size_t(m)*n;
    Buffer<double> a,b,reference,actual;
    Buffer<unsigned long long> wrong;
    wrong.reserve(1);
    auto upload = [&](Buffer<double>& dst, int count) {
        std::vector<double> x(std::size_t(count)*k);
        f.read(reinterpret_cast<char*>(x.data()),x.size()*8);
        dst.reserve(x.size());
        cuda_check(cudaMemcpy(dst.value,x.data(),x.size()*8,cudaMemcpyHostToDevice),"upload");
    };
    upload(a,m);
    upload(b,n);
    reference.reserve(size);
    actual.reserve(size);
    ozbench::GpuMethods methods(m,n,k);
    methods.run(Method::global,a.value,b.value,reference.value);
    std::vector<double> ref(size);
    cuda_check(cudaMemcpy(ref.data(),reference.value,size*8,cudaMemcpyDeviceToHost),"read reference");
    for (int i=0; i<w; ++i) {
        unsigned long long index,bits;
        f.read(reinterpret_cast<char*>(&index),8);
        f.read(reinterpret_cast<char*>(&bits),8);
        unsigned long long observed;
        std::memcpy(&observed,&ref.at(index),8);
        if (bits!=observed) throw std::logic_error("uniform mismatch against independent reference");
    }
    auto run = [&](const char* label, Method method, int q) {
        methods.force_repair_channels(q);
        cuda_check(cudaMemset(actual.value,0xff,size*8),"poison");
        methods.run(method,a.value,b.value,actual.value);
        cuda_check(cudaMemset(wrong.value,0,8),"zero counter");
        compare_words<<<unsigned((size+255)/256),256>>>(actual.value,reference.value,size,wrong.value);
        cuda_check(cudaGetLastError(),"compare");
        unsigned long long count;
        cuda_check(cudaMemcpy(&count,wrong.value,8,cudaMemcpyDeviceToHost),"count errors");
        std::cout<<input.stem().string()<<','<<label<<','<<q<<','<<size<<','<<w<<','
                 <<count<<','<<methods.truncated_rectangles()<<','<<methods.repaired_outputs()<<','
                 <<methods.batch_calls()<<std::endl;
        if (count) throw std::logic_error("whole-product check failed");
    };
    run("joint",Method::automatic_joint,0);
    run("prefix",Method::automatic_prefix,0);
    for (int q : {18,20,22}) run("truncated",Method::automatic_repair,q);
    methods.set_schedule(4,true);
    run("concurrent",Method::automatic_joint,0);
}

int main(int argc,char** argv) try {
    if (argc<2) throw std::invalid_argument("provide rectangular binary captures");
    std::cout<<"case,method,forced_q,outputs,independent_checks,mismatches,truncated,repairs,batches\n";
    for (int i=1;i<argc;++i) check(argv[i]);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
