// Exact byte-identity test with block aggregation. No early exit before
// __syncthreads_or: inactive tail lanes must also participate.
__global__ void block_identity(const double* a, const double* bt, size_t length,
                               unsigned* mismatch) {
    bool differs = false;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
         i < length; i += size_t(blockDim.x)*gridDim.x) {
        if (__double_as_longlong(a[i]) != __double_as_longlong(bt[i])) {
            differs = true;
            break;
        }
    }
    const int any = __syncthreads_or(differs);
    if (threadIdx.x == 0 && any) atomicExch(mismatch, 1u);
}
