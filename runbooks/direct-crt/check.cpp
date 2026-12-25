#include "direct.hpp"
#include "qozaki_residue_input.hpp"
#include <iostream>
#include <random>

using exact::cpp_int;
using Row = std::vector<double>;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void report(const std::string& name, const direct::Counters& c) {
    std::cout << name << " outputs=" << c.direct + c.garner + c.wide + c.zero_plan
              << " direct=" << c.direct << " garner=" << c.garner
              << " wide=" << c.wide << " zero_plan=" << c.zero_plan << '\n';
}

// Use unbounded integers for both the oracle and the check of the uncentered interval.
static void check_prefixes() {
    const auto& m = residue::moduli();
    require(m.prime.size() == 54 && boost::multiprecision::msb(m.product.back()) == 334,
            "unexpected prime basis");
    std::mt19937_64 rng(20261222);
    unsigned checks = 0, certified = 0;
    for (int q = 1; q <= residue::max_channels(); ++q) {
        const auto& product = m.product[q];
        const cpp_int largest = (product - 1) / 2;
        auto check = [&](const cpp_int& s, int exponent) {
            direct::Audit audit{q};
            cpp_int numerator = 0;
            for (int t = 0; t < q; ++t) {
                const auto& c = direct::plan(q)[t];
                const int signed_r = static_cast<int>(s % c.p);
                const unsigned r = signed_r < 0 ? signed_r + static_cast<int>(c.p) : signed_r;
                audit.add(t, r);
                numerator += (r * c.inverse % c.p) * (product / c.p);
            }
            const auto& bounds = audit.reference;
            const cpp_int scaled = numerator << direct::fractional_bits;
            require(cpp_int(bounds.lower) * product <= scaled &&
                    scaled <= cpp_int(bounds.lower + bounds.width) * product,
                    "fixed-point enclosure missed the rational sum");
            const auto value = audit.certify(exponent);
            if (value) {
                require(exact::bits(*value) == exact::bits(exact::round_binary(s, exponent)),
                        "incorrect direct certificate");
                ++certified;
            }
            ++checks;
        };
        check(0, 0);
        check(largest, 0);
        check(-largest, 0);
        check(1, -1075);
        check(-1, -1075);
        for (int i = 0; i < 256; ++i) {
            cpp_int s = 0;
            for (int limb = 0; limb < 6; ++limb) s = (s << 64) + rng();
            s %= largest + 1;
            if (i & 1) s = -s;
            check(s, static_cast<int>(rng() % 4195) - 2148);
        }
    }
    const auto& p = m.product.back();
    const auto half = direct::unit / 2;
    require(!direct::Interval{half - 1, 2}.certify(p, 0) &&
            !direct::Interval{half, 0}.certify(p, 0) &&
            !direct::Interval{direct::unit - 1, 2}.certify(p, 0),
            "ambiguous centering or sign must fall back");
    std::cout << "prefixes=" << m.prime.size() << " exact_enclosures=" << checks
              << " direct=" << certified << " ambiguous=" << checks - certified << '\n';
}

#if OZAKI_ENABLE_DIRECT_CRT
static void check_device_arithmetic() {
    unsigned residues = 0, endpoints = 0;
    for (int q = 1; q <= residue::max_channels(); ++q) {
        for (int t = 0; t < q; ++t) {
            for (unsigned r = 0; r < direct::plan(q)[t].p; ++r) {
                direct::Audit{q}.add(t, r);
                ++residues;
            }
        }
        const auto& product = residue::moduli().product[q];
        const auto words = direct::words(product);
        for (int bit = 0; bit < 121; ++bit) {
            const auto power = direct::Fixed{1} << bit;
            for (const auto magnitude : {power, 2 * power - 1}) {
                const cpp_int integer = cpp_int(magnitude) * product;
                const int top = static_cast<int>(boost::multiprecision::msb(integer));
                for (int target : {-1076, -1075, -1074, -1023, -1022, 0, 1023, 1024}) {
                    const int exponent = target - top;
                    const bool negative = (bit + q + target) % 2 != 0;
                    const auto result = ozgpu::direct_detail::endpoint(
                        magnitude, words.data(), static_cast<int>(words.size()),
                        exponent + direct::fractional_bits, negative);
                    require(result == exact::bits(exact::round_binary(negative ? -integer : integer,
                                                                      exponent)),
                            "device endpoint mismatch");
                    ++endpoints;
                }
            }
        }
    }
    // Force a tie, then flip one discarded low bit. The whole rounding decision
    // depends on the sticky bit, with all other high words unchanged.
    for (int offset : {-1, 0, 1}) {
        const cpp_int integer = (cpp_int(1) << 334) + (cpp_int(1) << 281) + offset;
        const auto words = direct::words(integer);
        const auto rounded = ozgpu::direct_detail::endpoint(
            1, words.data(), static_cast<int>(words.size()), direct::fractional_bits - 334, false);
        require(rounded == exact::bits(1.) + (offset > 0), "discarded bit changed rounding");
        ++endpoints;
    }
    const auto half = direct::unit / 2;
    const unsigned p = 251;
    unsigned long long bits;
    require(!ozgpu::DirectInterval{half - 1, 2}.certify(&p, 1, 0, bits) &&
            !ozgpu::DirectInterval{half, 0}.certify(&p, 1, 0, bits) &&
            !ozgpu::DirectInterval{direct::unit - 1, 2}.certify(&p, 1, 0, bits),
            "device failed to reject ambiguous interval");
    std::cout << "host_device_residues=" << residues << " endpoint_checks=" << endpoints << '\n';
}
#endif

static void check_boundaries() {
    direct::Counters counts;
    auto check = [&](const Row& a, const Row& b, std::uint64_t expected) {
        const int q = residue::channels(residue::width(a.data(), a.size()),
                                        residue::width(b.data(), b.size()), a.size());
        const auto left = residue::encode(a.data(), a.size(), 1, q);
        const auto right = residue::encode(b.data(), b.size(), 1, q);
        const auto result = exact::bits(direct::dot(left, right, q, counts));
        require(result == expected && result == exact::bits(exact::dot(a, b)) &&
                result == exact::bits(residue::dot(left, right, q)), "boundary mismatch");
    };
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double giant = std::numeric_limits<double>::max();
    const auto one = exact::bits(1.0);
    check({}, {}, 0);
    check({-0.0}, {giant}, 0);
    check({1., -1.}, {1., 1.}, 0);
    check({1., 0x1p-53}, {1., 1.}, one);
    check({1., 0x1.8p-52}, {1., 1.}, one + 2);
    check({1., 0x1p-53, 0x1p-104}, {1., 1., 1.}, one + 1);
    check({1., 0x1p-53, -0x1p-104}, {1., 1., 1.}, one);
    check({0x1p120, 0x1p-80, -0x1p120}, {1., 1., 1.}, exact::bits(0x1p-80));
    check({tiny}, {0.5}, 0);
    check({tiny}, {-0.5}, exact::sign_mask);
    check({tiny}, {1.5}, 2);
    check({tiny}, {-0.25}, exact::sign_mask);
    check({0x1p-1022, -tiny}, {1., 0.5}, exact::bits(0x1p-1022));
    check({giant, 0x1p970}, {1., 1.}, exact::infinity_bits);
    check({giant, 0x1p970, -0x1p917}, {1., 1., 1.}, exact::bits(giant));
    check({giant}, {-2.}, exact::sign_mask | exact::infinity_bits);
    check({giant, -giant, tiny}, {1., 1., 1.}, 1);
    check(Row(137439, 125.), Row(137439, -125.), exact::bits(-137439. * 125 * 125));
    require(counts.direct && counts.garner && counts.wide && counts.zero_plan, "missing path");
    for (double value : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()}) {
        try { check({0.}, {value}, 0); }
        catch (const std::domain_error&) { continue; }
        throw std::runtime_error("non-finite operand accepted");
    }
    const double x = 1.;
    const auto row = residue::encode(&x, 1, 1, 0);
    bool rejected = false;
    try { direct::dot(row, row, 0, counts); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "short prefix accepted");
    report("boundary", counts);
}

static void replay(const std::filesystem::path& file) {
    const auto data = qozaki::read_case(file);
    const auto plan = qozaki::make_plan(data);
    auto encode = [](const qozaki::Rows& rows, const std::vector<qozaki::PlanRow>& plans) {
        std::vector<residue::Row> result;
        for (std::size_t i = 0; i < rows.size(); ++i)
            result.push_back(residue::encode(rows[i].data(), rows[i].size(), 1, plans[i].required));
        return result;
    };
    const auto a = encode(data.a, plan.left);
    const auto b = encode(data.bt, plan.right);
    direct::Counters counts;
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            const auto index = i * b.size() + j;
            const int q = plan.counts[index];
            const auto actual = exact::bits(direct::dot(a[i], b[j], q, counts));
            require(actual == data.references[index] &&
                    actual == exact::bits(residue::dot(a[i], b[j], q)), "matrix mismatch");
        }
    }
    report(file.filename().string(), counts);
}

int main(int argc, char** argv) {
#if OZAKI_ENABLE_DIRECT_CRT
    check_device_arithmetic();
#endif
    check_prefixes();
    check_boundaries();
    for (int i = 1; i < argc; ++i) replay(argv[i]);
    std::cout << "mismatches=0\n";
}
