#include "gpu_methods.cuh"
#ifdef ENABLE_OZBLAS
#include "baseline/ozblas_adapter.hpp"
#endif
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>

using namespace std::chrono;
template<class T> T read_word(std::ifstream& in) {
    T x; in.read(reinterpret_cast<char*>(&x),sizeof(T)); return x;
}
void cuda_check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { cuda_check(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};
struct Check {uint64_t index, bits;};
static uint64_t ordered(uint64_t x) { return (x>>63)?~x:(x^(1ULL<<63)); }

__global__ void gather_checks(const double* out, const uint64_t* ids, uint64_t* bits, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) bits[i] = __double_as_longlong(out[ids[i]]);
}

const std::vector<std::string> method_names = {"global", "tile16", "group8", "native", "auto", "group4", "group16", "group32", "auto-mixed"
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
    , "auto-timed", "auto-dp", "auto-joint", "auto-prefix"
#if OZAKI_ENABLE_DIRECT_CRT
    , "auto-repair"
#endif
#endif
#ifdef ENABLE_OZBLAS
    , "ozblas_nearsum"
#endif
};

std::vector<int> parse_methods(const std::string& list) {
    std::istringstream tokens(list);
    std::string name;
    std::vector<int> methods;
    while (std::getline(tokens,name,',')) {
        auto it = std::find(method_names.begin(), method_names.end(), name);
        if (it == method_names.end()) throw std::invalid_argument("unavailable method: " + name);
        int m = static_cast<int>(it - method_names.begin());
        if (std::find(methods.begin(), methods.end(), m) != methods.end())
            throw std::invalid_argument("repeated method: " + name);
        methods.push_back(m);
    }
    if (methods.empty()) throw std::invalid_argument("empty method list");
    return methods;
}

void bench(const std::filesystem::path& path,int repetitions,std::ostream& os,
           std::vector<int> order, bool paired_warmup, int max_slab_rows, int panel_size, int channel_batch, bool overlap) {
    std::ifstream in(path,std::ios::binary); in.exceptions(std::ios::badbit|std::ios::failbit);
    int m=read_word<uint32_t>(in), n=read_word<uint32_t>(in), k=read_word<uint32_t>(in);
    auto count=read_word<uint32_t>(in);
    if (m <= 0 || n <= 0 || k <= 0 || !count) throw std::runtime_error("invalid case dimensions or no reference checks");
    std::vector<double> a(size_t(m)*k), bt(size_t(n)*k);
    in.read(reinterpret_cast<char*>(a.data()),a.size()*8);
    in.read(reinterpret_cast<char*>(bt.data()),bt.size()*8);
    std::vector<Check> checks(count);
    std::vector<uint64_t> ids(count), observed(count);
    size_t outputs = static_cast<size_t>(m) * n;
    for (std::size_t j=0;j<count;++j) {
        checks[j]={read_word<uint64_t>(in),read_word<uint64_t>(in)};
        if (checks[j].index >= outputs) throw std::runtime_error("check index out of bounds");
        ids[j]=checks[j].index;
    }
    Buffer<double> da(a.size()), db(bt.size()), dc(outputs);
    Buffer<uint64_t> dids(count), dbits(count);
    cuda_check(cudaMemcpy(dids.p,ids.data(),ids.size()*sizeof(ids[0]),cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(da.p,a.data(),a.size()*8,cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(db.p,bt.data(),bt.size()*8,cudaMemcpyHostToDevice));
    ozbench::GpuMethods methods(m,n,k,max_slab_rows,panel_size);
    methods.set_schedule(channel_batch, overlap);
#ifdef ENABLE_OZBLAS
    OzblasNearSum oz;
#endif
    auto run = [&](int method) {
#ifdef OZAKI_ENABLE_ADAPTIVE_SELECTOR
#if OZAKI_ENABLE_DIRECT_CRT
        if (method_names[method] == "auto-repair") methods.run(ozbench::Method::automatic_repair,da.p,db.p,dc.p);
        else
#endif
        if (method_names[method] == "auto-prefix") methods.run(ozbench::Method::automatic_prefix,da.p,db.p,dc.p);
        else if (method_names[method] == "auto-joint") methods.run(ozbench::Method::automatic_joint,da.p,db.p,dc.p);
        else if (method_names[method] == "auto-dp") methods.run(ozbench::Method::automatic_dp,da.p,db.p,dc.p);
        else
#endif
#ifdef ENABLE_OZBLAS
        if(method_names[method]=="ozblas_nearsum") oz.gemm(da.p,db.p,dc.p,m,n,k);
        else
#endif
        methods.run(static_cast<ozbench::Method>(method),da.p,db.p,dc.p);
        cuda_check(cudaDeviceSynchronize());
    };
    std::mt19937 rng(47219);
    for(int rep=paired_warmup ? 0 : -1;rep<repetitions;++rep) {
        std::shuffle(order.begin(),order.end(),rng);
        for(auto method:order) {
            const bool certified = method_names[method] != "native" && method_names[method] != "ozblas_nearsum";
            const bool automatic = method_names[method].rfind("auto",0) == 0;
            if (paired_warmup) run(method);
            cuda_check(cudaMemset(dc.p,0xff,outputs*sizeof(double))); // catch unwritten outputs
            cuda_check(cudaDeviceSynchronize());
            auto begin=steady_clock::now();
            run(method);
            double ms=duration<double,std::milli>(steady_clock::now()-begin).count();
#if defined(OZAKI_ENABLE_ADAPTIVE_SELECTOR) && OZAKI_ENABLE_DIRECT_CRT
            if (rep==0 && method_names[method]=="auto-repair")
                std::cerr<<path.stem().string()<<" truncated="<<methods.truncated_rectangles()
                         <<" repairs="<<methods.repaired_outputs()<<'\n';
#endif
            if(rep==0 && certified && panel_size)
                std::cerr<<path.stem().string()<<' '<<method_names[method]<<": batches="<<methods.batch_calls()
                         <<" low_precision_products="<<methods.low_precision_products()
                         <<" fallback_rectangles="<<methods.fallback_rectangles()<<'\n';
            gather_checks<<<(count+255LL)/256,256>>>(dc.p,dids.p,dbits.p,count);
            cuda_check(cudaGetLastError());
            cuda_check(cudaMemcpy(observed.data(),dbits.p,observed.size()*sizeof(observed[0]),cudaMemcpyDeviceToHost));
            unsigned wrong=0, nonfinite=0; uint64_t max_ulp=0;
            for(std::size_t j=0; j<checks.size(); ++j) {
                const auto& v=checks[j];
                uint64_t got=observed[j];
                if(got==v.bits) continue;
                if(!wrong && certified)
                    std::cerr<<path<<" method="<<method_names[method]<<" index="<<v.index<<" expected="<<std::hex<<v.bits<<" observed="<<got<<std::dec<<'\n';
                ++wrong;
                if(((got>>52)&2047)==2047 || ((v.bits>>52)&2047)==2047){++nonfinite;continue;}
                auto x=ordered(got), y=ordered(v.bits);
                max_ulp=std::max(max_ulp,x>=y?x-y:y-x);
            }
            const auto selected = methods.selected();
            std::string plan = method_names[method];
            if (automatic && (selected == ozbench::Method::global || selected == ozbench::Method::group8 ||
                              selected == ozbench::Method::group32))
                plan = method_names[static_cast<int>(selected)];
            if(rep>=0) os<<path.stem().string()<<','<<m<<','<<n<<','<<k<<','<<rep<<','<<method_names[method]<<','<<std::fixed<<std::setprecision(6)<<ms<<','<<checks.size()<<','<<wrong<<','<<nonfinite<<','<<max_ulp<<','<<plan<<std::endl;
            if(wrong && certified) throw std::runtime_error("incorrect rounding in experimental path");
        }
    }
    std::cerr<<"completed "<<path.stem().string()<<'\n';
}
int main(int argc,char** argv) {
    if(argc<4) {std::cerr<<"usage: gpu_bench repetitions output.csv [--methods=global,group8,native] [--paired-warmup] [--overlap-pack] [--channel-batch=N] [--slab-rows=N | --panel-size=N] files.bin...\n";return 1;}
    try {
        int repetitions=std::stoi(argv[1]);
        if (repetitions < 1) throw std::invalid_argument("positive repetitions required");
        std::vector<int> order(method_names.size());
        std::iota(order.begin(),order.end(),0);
        std::vector<std::filesystem::path> files;
        bool paired_warmup=false, overlap=false;
        int channel_batch=ozgpu::max_q;
        int max_slab_rows=std::numeric_limits<int>::max();
        int panel_size=0;
        for (int i=3; i<argc; ++i) {
            const std::string arg=argv[i];
            if (arg=="--paired-warmup") paired_warmup=true;
            else if (arg=="--overlap-pack") overlap=true;
            else if (arg.rfind("--channel-batch=",0)==0) channel_batch=std::stoi(arg.substr(16));
            else if (arg.rfind("--methods=",0)==0) order=parse_methods(arg.substr(10));
            else if (arg.rfind("--slab-rows=",0)==0) max_slab_rows=std::stoi(arg.substr(12));
            else if (arg.rfind("--panel-size=",0)==0) panel_size=std::stoi(arg.substr(13));
            else if (arg.rfind("--",0)==0) throw std::invalid_argument("unknown option: " + arg);
            else files.emplace_back(arg);
        }
        if (files.empty()) throw std::invalid_argument("no input files");
        std::ofstream os(argv[2]);
        os.exceptions(std::ios::badbit|std::ios::failbit);
        os<<"case,m,n,k,rep,method,ms,checked,mismatches,nonfinite_mismatches,max_finite_ulp,selected\n";
        for(const auto& file:files) bench(file,repetitions,os,order,paired_warmup,max_slab_rows,panel_size,channel_batch,overlap);
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
