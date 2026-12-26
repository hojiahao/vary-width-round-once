// Summarize already SHA-checked .bin captures without retaining the operands.
#include "residue.hpp"
#include "planner_dp.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) try {
    if (argc < 2) throw std::invalid_argument("supply matrix captures");
    std::cout << "case,m,n,k,axis,width,count\n";
    for (int i = 1; i < argc; ++i) {
        const std::filesystem::path path(argv[i]);
        std::ifstream in(path, std::ios::binary);
        in.exceptions(std::ios::failbit | std::ios::badbit);
        std::array<std::uint32_t,4> header{};
        in.read(reinterpret_cast<char*>(header.data()), sizeof(header));
        const auto [m,n,k,checks] = header;
        if (!m || !n || !k || m > 1000000 || n > 1000000 || k > 1000000 ||
            std::filesystem::file_size(path) != 16 + 8ULL * (m+n) * k + 16ULL * checks)
            throw std::invalid_argument("invalid capture " + path.string());
        std::vector<double> row(k);
        for (char axis : {'A', 'B'}) {
            std::vector<int> widths(axis == 'A' ? m : n);
            for (int& width : widths) {
                in.read(reinterpret_cast<char*>(row.data()), sizeof(double) * k);
                width = residue::width(row.data(), k);
            }
            for (auto bin : ozadaptive::histogram(widths))
                std::cout << path.stem().string() << ',' << m << ',' << n << ',' << k
                          << ',' << axis << ',' << bin.width << ',' << bin.count << '\n';
        }
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
