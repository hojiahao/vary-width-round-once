// Included inside ozbench::detail after Buffer, Side and Partition.
static __global__ void segment_max_kernel(const double* data, int k,
                                          int segments, unsigned long long* output) {
    constexpr int threads = 128;
    __shared__ unsigned long long maxima[threads];
    const int row = blockIdx.x, segment = blockIdx.y, lane = threadIdx.x;
    const int first = static_cast<long long>(segment)*k/segments;
    const int last = static_cast<long long>(segment+1)*k/segments;
    unsigned long long largest = 0;
    for (long long j=static_cast<long long>(first)+lane; j<last; j+=threads) {
        const auto raw = static_cast<unsigned long long>(__double_as_longlong(data[static_cast<std::size_t>(row)*k+j]));
        const auto magnitude = raw & 0x7fffffffffffffffULL;
        if (magnitude > largest) largest = magnitude;
    }
    maxima[lane] = largest;
    __syncthreads();
    for (int offset = threads/2; offset; offset/=2) {
        if (lane < offset && maxima[lane+offset] > maxima[lane]) maxima[lane] = maxima[lane+offset];
        __syncthreads();
    }
    if (!lane) output[static_cast<std::size_t>(row)*segments+segment] = maxima[0];
}

struct SegmentScratch {
    Buffer<unsigned long long> device_maxima;
    std::vector<unsigned long long> raw;
    std::vector<int> scales;

    std::vector<ozsegment::Magnitude> scan(const double* input, const Side& side,
                                           const Partition& part, int k, int segments) {
        const auto rows = part.ids.size();
        const std::size_t entries = rows*segments;
        device_maxima.reserve(entries);
        raw.resize(entries);
        scales.resize(rows);
        segment_max_kernel<<<dim3(static_cast<unsigned>(rows),segments),128>>>(input,k,segments,device_maxima.value);
        cuda_check(cudaGetLastError(),"launch segment maxima");
        cuda_check(cudaMemcpy(raw.data(),device_maxima.value,entries*sizeof(raw[0]),cudaMemcpyDeviceToHost),"read segment maxima");
        cuda_check(cudaMemcpy(scales.data(),side.scale.value,rows*sizeof(int),cudaMemcpyDeviceToHost),"read row scales");
        std::vector<ozsegment::Magnitude> group_maxima(part.groups.size()*segments);
        for (std::size_t g=0; g<part.groups.size(); ++g) {
            const auto& group = part.groups[g];
            for (int i=0; i<group.count; ++i) {
                const int row = part.ids[group.id_start+i];
                for (int s=0; s<segments; ++s) {
                    auto& largest = group_maxima[g*segments+s];
                    auto value = ozsegment::scaled(raw[static_cast<std::size_t>(row)*segments+s],scales[row]);
                    if (ozsegment::less(largest,value)) largest = value;
                }
            }
        }
        return group_maxima;
    }
};
