// GPU equivalent of experiment.solve_verify. The two products share a planner
// and stay on the device; the optional full audit copies run outside the timer.
#include "gpu_methods.cuh"
#include <cusolverDn.h>
#include <math_constants.h>
#include <chrono>
#include <memory>

// This view crosses the shared library's C ABI.
struct Csr {
    const int *starts, *cols;
    const double* data;
};

namespace {
using ozbench::Method;
using ozbench::detail::Buffer;
using ozbench::detail::cuda_check;

struct SparseStorage {
    Buffer<int> starts, cols;
    Buffer<double> data;
    Csr upload(Csr src, int n) {
        const int nnz = src.starts[n];
        if (nnz <= 0) throw std::invalid_argument("empty input");
        starts.reserve(n+1);
        cols.reserve(nnz);
        data.reserve(nnz);
        cuda_check(cudaMemcpy(starts.value,src.starts,(n+1)*sizeof(int),cudaMemcpyHostToDevice),"row pointers");
        cuda_check(cudaMemcpy(cols.value,src.cols,nnz*sizeof(int),cudaMemcpyHostToDevice),"column indices");
        cuda_check(cudaMemcpy(data.value,src.data,nnz*sizeof(double),cudaMemcpyHostToDevice),"nonzeros");
        return {starts.value, cols.value, data.value};
    }
};

__global__ void expand(Csr a, int n, double* dense) {
    int i = blockIdx.x;
    for (int p=a.starts[i]+threadIdx.x; p<a.starts[i+1]; p+=blockDim.x)
        dense[std::size_t(a.cols[p])*n+i] = a.data[p];
}

// Match the CSR traversal and separate directed products and sums in outward.cpp.
__device__ double2 dot(Csr a, int i, const double* x) {
    double lo=0, hi=0;
    for (int p=a.starts[i]; p<a.starts[i+1]; ++p) {
        double v=x[a.cols[p]];
        lo=__dadd_rd(lo,__dmul_rd(a.data[p],v));
        hi=__dadd_ru(hi,__dmul_ru(a.data[p],v));
    }
    return make_double2(lo,hi);
}

__global__ void enclose(int n, Csr a, Csr b, const double* xt, const double* lambda,
                        double* bt, double* rt, double* bw, double* rw, int* info) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
    if (i>=n) return;
    auto col=std::size_t(j)*n;
    auto ax=dot(a,i,xt+col), bx=dot(b,i,xt+col);
    double q=-lambda[j];
    double low=__dadd_rd(ax.x,__dmul_rd(q,q>=0 ? bx.x : bx.y));
    double high=__dadd_ru(ax.y,__dmul_ru(q,q>=0 ? bx.y : bx.x));
    if (!(isfinite(low) && isfinite(high) && isfinite(bx.x) && isfinite(bx.y)
          && low<=high && bx.x<=bx.y)) atomicExch(info,1);
    bt[col+i]=bx.x;
    rt[col+i]=low;
    bw[col+i]=__dsub_ru(bx.y,bx.x);
    rw[col+i]=__dsub_ru(high,low);
}

__global__ void sum_widths(int n, const double* widths, double* errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double error=0;
    for (int j=0; j<n; ++j) error=__dadd_ru(error,widths[std::size_t(j)*n+i]);
    errors[i]=error;
}

__global__ void bound_rows(int n, const double* xt, const double* product,
                           const double* errors, bool identity, double* bounds) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double radius=0;
    for (int j=0; j<n; ++j) {
        auto k=std::size_t(i)*n+j;
        double p=product[k], d=identity && i==j ? 1.0 : 0.0;
        double upper=__dsub_ru(nextafter(p,CUDART_INF),d);
        double lower=__dsub_ru(d,nextafter(p,-CUDART_INF));
        radius=__dadd_ru(radius,fmax(upper,lower));
        radius=__dadd_ru(radius,__dmul_ru(fabs(xt[k]),errors[j]));
    }
    bounds[i]=radius;
}

__global__ void endpoints(int n, const double* lambda, const double* g, const double* r,
                          double* lower, double* upper, double* radii) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double gm=0, rm=0;
    for (int j=0; j<n; ++j) {
        gm=fmax(gm,g[j]);
        rm=fmax(rm,r[j]);
    }
    double den=__dsub_rd(1.0,gm);
    double radius=den>0 ? __dadd_ru(r[i],__dmul_ru(g[i],__ddiv_ru(rm,den))) : CUDART_INF;
    radii[i]=radius;
    lower[i]=__dsub_rd(lambda[i],radius);
    upper[i]=__dadd_ru(lambda[i],radius);
}

void check(cusolverStatus_t status) {
    if (status!=CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("cuSOLVER status "+std::to_string(status));
}

struct Workspace {
    int n;
    ozbench::GpuMethods engine;
    SparseStorage a,b;
    Buffer<double> xt,bt,rt,bw,rw,gp,rp,work,summary;
    Buffer<int> info;
    cusolverDnHandle_t solver{};
    explicit Workspace(int size) : n(size), engine(n,n,n) {
        for (auto ptr : {&xt,&bt,&rt,&bw,&rw,&gp,&rp}) ptr->reserve(std::size_t(n)*n);
        info.reserve(1);
        summary.reserve(8*n);
        check(cusolverDnCreate(&solver));
    }
    ~Workspace() { cusolverDnDestroy(solver); }

    void check_info(const char* stage) {
        int status;
        cuda_check(cudaMemcpy(&status,info.value,sizeof(int),cudaMemcpyDeviceToHost),stage);
        if (status) throw std::runtime_error(std::string(stage)+" info="+std::to_string(status));
    }

    void solve(Csr left, Csr right) {
        // cuSOLVER overwrites A with column-major X (row-major X^T). Reuse
        // the destroyed B as lower(BX)^T once the eigensolve has completed.
        const auto bytes=std::size_t(n)*n*sizeof(double);
        cuda_check(cudaMemset(xt.value,0,bytes),"zero A");
        cuda_check(cudaMemset(bt.value,0,bytes),"zero B");
        expand<<<n,128>>>(left,n,xt.value);
        expand<<<n,128>>>(right,n,bt.value);
        cuda_check(cudaGetLastError(),"expand CSR");
        int count=0;
        check(cusolverDnDsygvd_bufferSize(solver,CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER,n,xt.value,n,bt.value,n,summary.value,&count));
        if (count<=0) throw std::runtime_error("invalid eigensolver workspace");
        work.reserve(count);
        check(cusolverDnDsygvd(solver,CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER,n,xt.value,n,bt.value,n,summary.value,work.value,count,info.value));
        check_info("Dsygvd");
    }
};

Method method_for(int code) {
    switch(code) {
        case 0: return Method::global;
        case 32: return Method::group32;
        case -5: return Method::automatic_joint;
        default: throw std::invalid_argument("unknown GPU policy");
    }
}

int plan_code(Method chosen) {
    if (chosen==Method::global) return 0;
    if (chosen==Method::group8) return 8;
    if (chosen==Method::group32) return 32;
    return -5;
}
} // namespace

extern "C" const char* gpu_eigensystem(int n, Csr a, Csr b, int code, double* summary,
                                       double* times, int* plans, double* audit) {
    static thread_local std::unique_ptr<Workspace> state;
    static thread_local std::string error;
    try {
        if (n<=0 || n>65535) throw std::invalid_argument("invalid matrix order");
        auto policy=method_for(code);
        if (!state || state->n!=n) state=std::make_unique<Workspace>(n);
        auto& w=*state;
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        auto mark=[&](int k) {
            times[k]=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        Csr left=w.a.upload(a,n), right=w.b.upload(b,n);
        w.solve(left,right);
        mark(0);
        auto values=w.summary.value;
        auto be=values+n, re=be+n, g=re+n, r=g+n, lo=r+n, hi=lo+n, radii=hi+n;
        const int blocks=(n+127)/128;
        enclose<<<dim3(blocks,n),128>>>(n,left,right,w.xt.value,values,w.bt.value,w.rt.value,
                                       w.bw.value,w.rw.value,w.info.value);
        sum_widths<<<blocks,128>>>(n,w.bw.value,be);
        sum_widths<<<blocks,128>>>(n,w.rw.value,re);
        w.check_info("sparse enclosure");
        mark(1);
        w.engine.run(policy,w.xt.value,w.bt.value,w.gp.value);
        plans[0]=plan_code(w.engine.selected());
        mark(2);
        w.engine.run(policy,w.xt.value,w.rt.value,w.rp.value);
        plans[1]=plan_code(w.engine.selected());
        mark(3);
        bound_rows<<<blocks,128>>>(n,w.xt.value,w.gp.value,be,true,g);
        bound_rows<<<blocks,128>>>(n,w.xt.value,w.rp.value,re,false,r);
        endpoints<<<blocks,128>>>(n,values,g,r,lo,hi,radii);
        cuda_check(cudaGetLastError(),"certificate");
        cuda_check(cudaMemcpy(summary,values,8*n*sizeof(double),cudaMemcpyDeviceToHost),"read certificate");
        mark(4);
        if (audit) {
            auto count=std::size_t(n)*n;
            for (auto ptr : {w.xt.value,w.bt.value,w.rt.value,w.gp.value,w.rp.value}) {
                cuda_check(cudaMemcpy(audit,ptr,count*sizeof(double),cudaMemcpyDeviceToHost),"audit copy");
                audit+=count;
            }
        }
        return nullptr;
    } catch (const std::exception& e) {
        error=e.what();
        return error.c_str();
    }
}
