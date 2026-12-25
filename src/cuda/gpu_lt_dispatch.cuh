// Included inside ozbench::detail. The optional selector belongs to one GPU
// and one GpuMethods instance. Keep the packed leading dimensions and strides:
// a row slab can be narrower than the distance between adjacent planes.
struct LtShape {
    int m, n, k, batch;
    long long stride_a, stride_b;
    bool operator<(const LtShape& rhs) const {
        return std::tie(m,n,k,batch,stride_a,stride_b) <
               std::tie(rhs.m,rhs.n,rhs.k,rhs.batch,rhs.stride_a,rhs.stride_b);
    }
};

class LtDispatch {
    static constexpr std::size_t workspace_bytes = 32ULL << 20;

    struct Plan {
        cublasLtMatmulDescOpaque_t operation{};
        cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
        cublasLtMatmulAlgo_t algorithm{};
        int rank = -1;
        int available = 0, tested = 0;
        float reference_ms = 0, best_ms = 0;
        std::size_t calls = 0;

        explicit Plan(const LtShape& shape) {
            blas_check(cublasLtMatmulDescInit(&operation, CUBLAS_COMPUTE_32I, CUDA_R_32I),
                       "Lt integer multiply");
            const cublasOperation_t transpose = CUBLAS_OP_T;
            blas_check(cublasLtMatmulDescSetAttribute(&operation, CUBLASLT_MATMUL_DESC_TRANSA,
                       &transpose, sizeof(transpose)), "Lt transpose A");
            auto layout = [&](cublasLtMatrixLayout_t desc, cudaDataType_t type,
                              int rows, int cols, int64_t stride) {
                blas_check(cublasLtMatrixLayoutInit(desc, type, rows, cols, rows), "Lt layout");
                blas_check(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                           &shape.batch, sizeof(shape.batch)), "Lt batch");
                blas_check(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                           &stride, sizeof(stride)), "Lt stride");
            };
            layout(&a, CUDA_R_8I, shape.k, shape.m, shape.stride_a);
            layout(&b, CUDA_R_8I, shape.k, shape.n, shape.stride_b);
            layout(&c, CUDA_R_32I, shape.m, shape.n, int64_t(shape.m) * shape.n);
        }
    };
    struct Event {
        cudaEvent_t handle{};
        Event() { cuda_check(cudaEventCreate(&handle), "create Lt timing event"); }
        ~Event() { cudaEventDestroy(handle); }
    };
    Event begin_, end_;
    Buffer<unsigned char> workspace_;
    cublasLtHandle_t handle_{};
    std::map<LtShape,Plan> plans_;
    bool frozen_ = false;

    template<class Op> float measure(Op op) {
        std::array<float, 3> times{};
        for (float& ms : times) {
            cuda_check(cudaEventRecord(begin_.handle), "start INT8 pilot");
            op();
            cuda_check(cudaEventRecord(end_.handle), "stop INT8 pilot");
            cuda_check(cudaEventSynchronize(end_.handle), "synchronize INT8 pilot");
            cuda_check(cudaEventElapsedTime(&ms, begin_.handle, end_.handle), "time INT8 pilot");
        }
        std::sort(times.begin(), times.end());
        return times[1];
    }

public:
    LtDispatch() {
        workspace_.reserve(workspace_bytes);
        blas_check(cublasLtCreate(&handle_), "create Lt handle");
    }
    ~LtDispatch() { cublasLtDestroy(handle_); }
    void freeze() { frozen_ = true; }
    const auto& plans() const { return plans_; }

    template<class Baseline>
    void run(LtShape shape, const signed char* a, const signed char* b, int* out, Baseline standard) {
        auto [it, fresh] = plans_.try_emplace(shape, shape);
        Plan& plan = it->second;
        auto launch = [&](const cublasLtMatmulAlgo_t& algorithm) {
            const int one = 1, zero = 0;
            return cublasLtMatmul(handle_, &plan.operation, &one, a, &plan.a, b, &plan.b,
                                  &zero, out, &plan.c, out, &plan.c, &algorithm,
                                  workspace_.value, workspace_bytes, nullptr);
        };
        if (fresh) {
            if (frozen_) throw std::logic_error("unseen INT8 layout during timed replay");
            cublasLtMatmulPreferenceOpaque_t pref{};
            blas_check(cublasLtMatmulPreferenceInit(&pref), "Lt search preferences");
            const uint64_t capacity = workspace_bytes;
            blas_check(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                       &capacity, sizeof(capacity)), "Lt workspace cap");
            std::array<cublasLtMatmulHeuristicResult_t, 8> candidates{};
            const auto status = cublasLtMatmulAlgoGetHeuristic(handle_, &plan.operation,
                &plan.a, &plan.b, &plan.c, &plan.c, &pref, int(candidates.size()),
                candidates.data(), &plan.available);
            if (status == CUBLAS_STATUS_NOT_SUPPORTED) plan.available = 0;
            else blas_check(status, "Lt algorithm query");
            standard();
            plan.reference_ms = plan.best_ms = measure(standard);
            for (int i = 0; i < plan.available; ++i) {
                const auto& candidate = candidates[i];
                if (candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize > capacity)
                    continue;
                const auto warmup = launch(candidate.algo);
                if (warmup == CUBLAS_STATUS_NOT_SUPPORTED) continue;
                blas_check(warmup, "warm up Lt candidate");
                const float time = measure([&] { blas_check(launch(candidate.algo), "time Lt candidate"); });
                ++plan.tested;
                if (time < plan.best_ms) {
                    plan.algorithm = candidate.algo;
                    plan.rank = i;
                    plan.best_ms = time;
                }
            }
        }
        ++plan.calls;
        if (plan.rank < 0) standard();
        else blas_check(launch(plan.algorithm), "execute selected Lt algorithm");
    }
};
