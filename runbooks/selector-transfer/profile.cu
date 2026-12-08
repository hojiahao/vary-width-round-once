// Synthetic calibration for the four GPU stages used by the certified engine.
#include "gpu_methods.cuh"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

using ozbench::detail::blas_check;
using ozbench::detail::cuda_check;
using ozbench::detail::Buffer;

template <class F>
void observe(const char* stage, int m, int n, int k, int q, int garner, F op) {
    op();
    cuda_check(cudaDeviceSynchronize(), "warm up stage");
    for (int rep = 0; rep < 5; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        op();
        cuda_check(cudaDeviceSynchronize(), "finish timed stage");
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << stage << ',' << m << ',' << n << ',' << k << ',' << q
                  << ',' << garner << ',' << rep << ',' << elapsed << '\n';
    }
}

void calibrate(int m, int n, int k, cublasHandle_t handle, const ozgpu::Tables& tables) {
    const int pm = ozbench::detail::padded(m, 16), pn = ozbench::detail::padded(n, 16);
    const int pk = ozbench::detail::padded(k, 32);
    Buffer<double> a, bt, out;
    Buffer<signed char> pa, pb;
    Buffer<int> planes, ids, scale_a, scale_b, width;
    const long long sa = static_cast<long long>(pm) * pk, sb = static_cast<long long>(pn) * pk;
    const long long sc = static_cast<long long>(pm) * pn;
    a.reserve(std::size_t(m) * k);
    bt.reserve(std::size_t(n) * k);
    out.reserve(std::size_t(m) * n);
    pa.reserve(sa * 48);
    pb.reserve(sb * 48);
    planes.reserve(sc * 48);
    const int max_rows = std::max(m, n);
    std::vector<int> host_ids(max_rows);
    std::iota(host_ids.begin(), host_ids.end(), 0);
    ids.reserve(max_rows);
    width.reserve(max_rows);
    scale_a.reserve(m);
    scale_b.reserve(n);
    cuda_check(cudaMemcpy(ids.value, host_ids.data(), sizeof(int) * max_rows,
                          cudaMemcpyHostToDevice), "prepare identity permutation");
    std::mt19937_64 rng(6071803ULL + m + 7ULL*n + 17ULL*k);
    std::uniform_real_distribution<double> dist(-1.,1.);
    for (auto entry : {std::make_pair(a.value, m), std::make_pair(bt.value, n)}) {
        std::vector<double> input(std::size_t(entry.second) * k);
        for (double& x : input) x = dist(rng);
        cuda_check(cudaMemcpy(entry.first, input.data(), input.size()*sizeof(double),
                              cudaMemcpyHostToDevice), "upload synthetic input");
    }
    cuda_check(ozgpu::scan(a.value,m,k,width.value,scale_a.value), "scan left");
    cuda_check(ozgpu::scan(bt.value,n,k,width.value,scale_b.value), "scan right");
    const int one = 1, zero = 0;
    for (int q : {4, 12, 24, 48}) {
        int garner = 0;
        for (int t = 0; t < q; ++t) garner += 1 + tables.used[t] + tables.used[t+1];
        auto pack_a = [&] {
            cuda_check(ozgpu::pack(a.value,k,scale_a.value,ids.value,m,pm,pk,q,pa.value),
                       "pack synthetic left");
        };
        observe("pack",m,1,k,q,garner,pack_a);
        cuda_check(ozgpu::pack(bt.value,k,scale_b.value,ids.value,n,pn,pk,q,pb.value),
                   "pack synthetic right");
        auto gemm = [&] {
            blas_check(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
               pm,pn,pk,&one,pa.value,CUDA_R_8I,pk,sa,pb.value,CUDA_R_8I,pk,sb,
               &zero,planes.value,CUDA_R_32I,pm,sc,q,CUBLAS_COMPUTE_32I,
               CUBLAS_GEMM_DEFAULT_TENSOR_OP), "time strided-batched GEMM");
        };
        observe("gemm",m,n,k,q,garner,gemm);
        observe("recover",m,n,k,q,garner,[&] {
            cuda_check(ozgpu::recover(planes.value,pm,pn,m,n,q,ids.value,ids.value,
                       scale_a.value,scale_b.value,out.value,n), "time CRT reconstruction");
        });
    }
    observe("wide",m,n,k,-1,0,[&] {
        ozwide::rectangle(a.value,bt.value,out.value,m,n,k,ids.value,ids.value,m,n);
    });
}

int main() {
    try {
        cuda_check(ozgpu::setup(), "initialize tables");
        ozgpu::Tables tables{};
        cuda_check(cudaMemcpyFromSymbol(&tables,ozgpu::tables,sizeof(tables)), "get CRT tables");
        ozbench::detail::BlasHandle handle;
        const int shapes[][3] = {{16,16,64},{16,256,512},{256,16,256},{47,53,129},
            {64,64,512},{128,128,128},{256,256,512},{512,64,1024},{128,512,512},
            {512,512,1024},{1024,256,1024},{64,512,1536},{1024,1024,512}};
        std::cout << std::setprecision(12) << "stage,m,n,k,q,garner,rep,ms\n";
        for (const auto& shape : shapes) {
            calibrate(shape[0],shape[1],shape[2],handle.value,tables);
            std::cout.flush();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
