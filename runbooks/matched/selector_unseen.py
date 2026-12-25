"""Generate 60 unseen rectangular products with 512 exact witnesses each.

python3 selector_unseen.py --output unseen-inputs
Pass --inputs unseen-inputs --manifest unseen-inputs/manifest.csv to selector_trial.py.
The temporary generator uses g++ and the project's exact.hpp for binary64 rounding.
"""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from run_matched import digest, read_manifest, write_csv


BASE = ((4096, 48, 128), (3073, 95, 193), (2048, 320, 256),
        (1535, 257, 997), (1024, 768, 1536), (513, 385, 768))
SHAPES = [shape for m, n, k in BASE for shape in ((m, n, k), (n, m, k))]
MODES = ("plain", "rare_a", "rare_b", "staircase", "quarter")
REFERENCES = 512
SEED = 202612230


GENERATOR = r"""
#include "exact.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <string>

using Matrix = std::vector<std::vector<double>>;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

Matrix operand(u32 rows, u32 k, const std::string& mode, bool left, bool longer, u64 seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    std::vector<int> spans(rows, 0);
    if (mode == (left ? "rare_a" : "rare_b"))
        std::fill_n(spans.begin(), std::max(1u, rows/32), 68);
    if (mode == "quarter")
        std::fill_n(spans.begin(), rows/4, 36);
    if (mode == "staircase") {
        const int steps[] = {0, 12, 28, 55};
        for (u32 i = 0; i < rows; ++i) spans[i] = longer ? steps[i%4] : 12;
    }
    std::shuffle(spans.begin(), spans.end(), rng);
    Matrix result(rows, std::vector<double>(k));
    for (u32 i = 0; i < rows; ++i) {
        const int width = spans[i];
        std::uniform_int_distribution<int> shift(0, width);
        for (u32 h = 0; h < k; ++h) {
            if (mode == "plain") {
                const double value = normal(rng);
                if (value == 0. || std::ilogb(std::abs(value)) < -32 || std::ilogb(std::abs(value)) > 4)
                    throw std::runtime_error("normal sample exceeds the fixed exponent envelope");
                result[i][h] = value;
            } else {
                // Force both endpoints. Sign and all 52 fraction bits stay random.
                const int offset = h == 0 ? 0 : h == 1 ? width : shift(rng);
                const u64 random = rng() & (exact::sign_mask | exact::fraction_mask);
                result[i][h] = exact::from_bits(random | (u64(1023-offset) << 52));
            }
        }
    }
    return result;
}

template<class T>
void write_word(std::ostream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

int main(int argc, char** argv) {
    if (argc != 8) return 2;
    const u32 m = std::stoul(argv[3]), n = std::stoul(argv[4]), k = std::stoul(argv[5]);
    const u32 seed = std::stoul(argv[6]), refs = std::stoul(argv[7]);
    const u32 endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1 || k < 2 || u64(m)*n < refs) return 3;
    const auto a = operand(m, k, argv[2], true, m > n, seed ^ 0x73289ab1u);
    const auto bt = operand(n, k, argv[2], false, n > m, seed ^ 0xdef87597u);
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[1], std::ios::binary);
    for (u32 value : {m, n, k, refs}) write_word(out, value);
    for (const auto* matrix : {&a, &bt})
        for (const auto& row : *matrix)
            out.write(reinterpret_cast<const char*>(row.data()), sizeof(double)*k);
    std::mt19937_64 rng(seed ^ 0xc5aefa2f969bfc0bULL);
    std::uniform_int_distribution<u64> index(0, u64(m)*n-1);
    std::set<u64> coordinates;
    while (coordinates.size() < refs) coordinates.insert(index(rng));
    for (auto p : coordinates) {
        write_word(out, p);
        write_word(out, exact::bits(exact::dot(a[p/n], bt[p%n])));
    }
    out.close();
}
"""


def generate(output, include, shapes=SHAPES, *, manifest_only=False):
    prior = {tuple(int(r[key]) for key in ("m", "n", "k")) for r in read_manifest()}
    if len(set(shapes)) != len(shapes) or prior.intersection(shapes):
        raise ValueError("repeated or previously measured shape")
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    with TemporaryDirectory(prefix="unseen-") as tmp:
        exe = Path(tmp) / "generate"
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", str(include), "-x", "c++",
                        "-", "-o", str(exe)], input=GENERATOR, text=True, check=True)
        for m, n, k in shapes:
            for mode in MODES:
                seed = SEED + len(manifest)
                name = f"{mode}_{m}x{n}x{k}_s{seed}"
                path = output / (name + ".bin")
                partial = path.with_suffix(".bin.tmp")
                subprocess.run([str(exe), str(partial), mode, *map(str, (m, n, k, seed, REFERENCES))],
                               check=True)
                if partial.stat().st_size != 16 + 8*(m+n)*k + 16*REFERENCES:
                    raise ValueError(f"invalid product size for {name}")
                partial.replace(path)
                split = "unseen-short-k" if k <= 256 else "unseen-long-k"
                manifest.append(dict(split=split, case=name, m=m, n=n, k=k,
                                     distribution=mode, seed=seed, references=REFERENCES,
                                     sha256=digest(path)))
                print(name, manifest[-1]["sha256"], flush=True)
                if manifest_only:
                    path.unlink()
    write_csv(output / "manifest.csv", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include", type=Path, default=Path(__file__).resolve().parents[2] / "include",
                        help="directory containing exact.hpp")
    args = parser.parse_args()
    generate(args.output, args.include)


if __name__ == "__main__":
    main()
