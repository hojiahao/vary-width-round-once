// Independent exact-dyadic reference for every output of a dense by sparse product.
// The host uses the reference integer accumulator, with sparse indexing confined to B.
#include "exact.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>

namespace {
template <class T> T read(std::istream& stream) {
    T value{};
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}
struct Nonzero {
    std::size_t k;
    exact::Dyadic value;
};
void check_npy_header(std::ifstream& gpu, std::size_t rows, std::size_t cols) {
    char prefix[6];
    gpu.read(prefix, sizeof(prefix));
    if (std::string(prefix,6) != std::string("\x93NUMPY",6))
        throw std::runtime_error("invalid npy prefix");
    const auto major = read<std::uint8_t>(gpu);
    read<std::uint8_t>(gpu);
    if (major < 1 || major > 3) throw std::runtime_error("unknown npy version");
    const auto hsize = major == 1 ? std::uint32_t(read<std::uint16_t>(gpu)) : read<std::uint32_t>(gpu);
    std::string header(hsize, '\0');
    gpu.read(header.data(), header.size());
    const auto shape = "(" + std::to_string(rows) + ", " + std::to_string(cols) + ")";
    if (header.find("'<f8'") == std::string::npos ||
        header.find("'fortran_order': False") == std::string::npos ||
        header.find(shape) == std::string::npos)
        throw std::runtime_error("expected matching little-endian C-order binary64 npy");
}
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: verify_sparse operands.bin product.npy");
    std::ifstream in(argv[1], std::ios::binary), gpu(argv[2], std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    gpu.exceptions(std::ios::failbit | std::ios::badbit);
    const auto m = read<std::uint32_t>(in), n = read<std::uint32_t>(in), k = read<std::uint32_t>(in);
    if (!m || !n || !k || read<std::uint32_t>(in) != 0) throw std::runtime_error("unexpected case header");
    check_npy_header(gpu, m, n);
    std::vector<double> left(std::size_t(m)*k);
    in.read(reinterpret_cast<char*>(left.data()), left.size()*sizeof(double));
    std::vector<std::vector<Nonzero>> columns(n);
    for (std::size_t j=0;j<n;++j) {
        for (std::size_t h=0;h<k;++h) {
            const auto b = exact::decompose(read<double>(in));
            if (b.significand) columns[j].push_back({h,b});
        }
    }
    std::size_t mismatches=0;
    for (std::size_t i=0;i<m;++i) {
        std::vector<exact::Dyadic> row(k);
        for (std::size_t h=0;h<k;++h) row[h]=exact::decompose(left[i*k+h]);
        for (const auto& column : columns) {
            int scale=std::numeric_limits<int>::max();
            for (const auto& z : column)
                if (row[z.k].significand) scale=std::min(scale,row[z.k].exponent+z.value.exponent);
            exact::cpp_int acc=0;
            for (const auto& z : column) {
                const auto a=row[z.k];
                if (!a.significand) continue;
                const exact::cpp_int term=exact::cpp_int(a.significand)*z.value.significand;
                acc+=term<<(a.exponent+z.value.exponent-scale);
            }
            const auto expected=exact::bits(exact::round_binary(acc,acc==0 ? 0 : scale));
            mismatches+=expected!=read<std::uint64_t>(gpu);
        }
    }
    if (in.rdbuf()->sgetc()!=EOF || gpu.rdbuf()->sgetc()!=EOF) throw std::runtime_error("trailing data");
    std::cout<<"rows,cols,inner,independent_exact_dots,bit_differences\n"
             <<m<<','<<n<<','<<k<<','<<std::size_t(m)*n<<','<<mismatches<<'\n';
    return mismatches ? 2 : 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
