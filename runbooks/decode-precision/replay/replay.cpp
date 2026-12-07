// CPU reference replay for one causal GQA layer. NPZ adapter: run.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Vec = std::vector<float>;

template<class T> std::vector<T> read_array(std::istream& in, size_t n) {
    std::vector<T> a(n);
    in.read(reinterpret_cast<char*>(a.data()), n * sizeof(T));
    if (!in) throw std::runtime_error("truncated capture");
    return a;
}

float bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(x));
    bits = (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U;
    std::memcpy(&x, &bits, sizeof(x));
    if (!std::isfinite(x)) throw std::runtime_error("outside finite BF16 range");
    return x;
}

double dot(const float* a, const float* b, int d) {
    double total = 0;
    for (int j = 0; j < d; ++j) total += static_cast<double>(a[j]) * b[j];
    return total;
}

float max_abs(const float* x, int d) {
    float m = 0;
    for (int j = 0; j < d; ++j) m = std::max(m, std::abs(x[j]));
    return m;
}

int magnitude(float x, float scale) {
    return scale == 0 ? 0 : std::min(7, static_cast<int>(std::floor(std::abs(double(x)) / scale + 0.5)));
}

size_t packed_bytes(int d, int bits) { return (static_cast<size_t>(d) * bits + 7) / 8; }

class Codes {
    std::vector<uint8_t> bytes;
    int width;
public:
    Codes(int d, int bits) : bytes(packed_bytes(d, bits)), width(bits) {}
    void set(int index, int code) {
        for (int b = 0; b < width; ++b) {
            size_t bit = size_t(index) * width + b;
            bytes[bit/8] |= ((code >> b) & 1) << (bit % 8);
        }
    }
    int get(int index) const {
        int code = 0;
        for (int b = 0; b < width; ++b) {
            size_t bit = size_t(index) * width + b;
            code |= ((bytes[bit/8] >> (bit % 8)) & 1) << b;
        }
        return code;
    }
};

enum Key { Source, Bfloat, Zero, Mid, Fine, Direct3, NumKeys };

// Symmetric eight-level INT3. Scale is independently fitted for each historical key
// without access to any query. Candidate clipping thresholds share the same FP32
// scale footprint as the nested codec. The grid fit does not promise global optimality.
void fit_direct_int3(const float* x, int d, float m, float* restored) {
    if (m == 0) {
        std::fill(restored, restored+d, 0.f);
        return;
    }
    auto index = [](float value, double step) {
        return std::clamp(int(std::floor(std::abs(double(value)) / (2 * step))), 0, 3);
    };
    float best_step = m / 7;
    double best_err = std::numeric_limits<double>::infinity();
    for (int candidate = 10; candidate <= 20; ++candidate) {
        const float step = static_cast<float>(double(m) * candidate / (16 * 7));
        double err = 0;
        for (int j = 0; j < d; ++j) {
            const double residual = std::abs(double(x[j])) - (2 * index(x[j], step) + 1) * step;
            err += residual * residual;
        }
        if (err < best_err) { best_err = err; best_step = step; }
    }
    Codes codes(d, 3);
    for (int j = 0; j < d; ++j) codes.set(j, (std::signbit(x[j]) << 2) | index(x[j], best_step));
    for (int j = 0; j < d; ++j) {
        int c = codes.get(j);
        restored[j] = ((c & 4) ? -1 : 1) * (2 * (c & 3) + 1) * best_step;
    }
}

struct KeyBank {
    std::array<Vec, NumKeys> data;
    Vec scale;
    KeyBank(Vec keys, int d) : scale(keys.size()/d) {
        data[Source] = std::move(keys);
        for (int k = 1; k < NumKeys; ++k) data[k].resize(data[Source].size());
        for (size_t row = 0; row < scale.size(); ++row) {
            const size_t start = row*d;
            const float* x = data[Source].data() + start;
            for (int j = 0; j < d; ++j) data[Bfloat][start+j] = bf16(x[j]);
            const float m = max_abs(x, d);
            const float step = m / 7;
            scale[row] = step;
            Codes high(d, 3), low(d, 1);
            for (int j = 0; j < d; ++j) {
                int mag = magnitude(x[j], step);
                high.set(j, (std::signbit(x[j]) << 2) | (mag >> 1));
                low.set(j, mag & 1);
            }
            for (int j = 0; j < d; ++j) {
                int h = high.get(j);
                const float signed_step = (h & 4) ? -step : step;
                int lower = 2 * (h & 3);
                data[Zero][start+j] = lower * signed_step;
                // The sign remains available even for magnitudes {0,1}. The last bin is {6,7}.
                data[Mid][start+j] = (lower + 0.5f) * signed_step;
                data[Fine][start+j] = (lower + low.get(j)) * signed_step;
            }
            fit_direct_int3(x, d, m, data[Direct3].data()+start);
        }
    }
};

struct Route { const char* coarse; const char* name; Key key; int qbits; int bits; };
constexpr Route routes[] = {
    {"standalone","reference_fp32",Source,32,32}, {"standalone","native_bf16",Bfloat,16,16},
    {"zero","base",Zero,4,3}, {"zero","key",Fine,4,4},
    {"zero","query",Zero,16,3}, {"zero","both",Fine,16,4},
    {"midpoint","base",Mid,4,3}, {"midpoint","key",Fine,4,4},
    {"midpoint","query",Mid,16,3}, {"midpoint","both",Fine,16,4},
    {"standalone","int3_bf16",Direct3,16,3}, {"standalone","int4_bf16",Fine,16,4}
};

std::vector<double> attend(const std::vector<double>& scores, const Vec& v,
                           int first, int kv_head, int n_kv, int d) {
    std::vector<double> out(d);
    auto largest = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (size_t t = 0; t < scores.size(); ++t) {
        const double prob = std::exp(scores[t] - largest);
        const float* value = v.data() + (size_t(first + t)*n_kv + kv_head)*d;
        sum += prob;
        for (int j = 0; j < d; ++j) out[j] += prob * value[j];
    }
    for (double& value : out) value /= sum;
    return out;
}

std::string csv_string(std::string s) {
    std::string out = "\"";
    for (char c : s) { if (c == '"') out.push_back('"'); out.push_back(c); }
    return out + '"';
}

void replay(const char* file, const std::string& labels) {
    std::ifstream in(file, std::ios::binary);
    auto dims = read_array<uint32_t>(in, 6);
    int npos=dims[0], nquery=dims[1], nt=dims[2], nkv=dims[3], d=dims[4], window=dims[5];
    if (npos<=0 || nquery<=0 || nt<=0 || nkv<=0 || d<=0 || nquery%nkv || window<0)
        throw std::runtime_error("invalid capture dimensions");
    const double score_scale = read_array<double>(in,1)[0];
    auto positions = read_array<uint32_t>(in, npos);
    auto queries = read_array<float>(in, size_t(npos)*nquery*d);
    auto keys = KeyBank(read_array<float>(in, size_t(nt)*nkv*d), d);
    auto values = read_array<float>(in, size_t(nt)*nkv*d);
    std::cout << "model,prompt,split,layer,position,head,kv_head,head_dim,coarse,route,q_format,k_bits,"
                 "history_k_read_bytes,history_k_stored_bytes,output_sse,reference_norm_sq,score_sse,"
                 "score_count,q_mse,q_l2,q_peak_ratio,history_k_scale_mean\n" << std::setprecision(17);
    for (int p = 0; p < npos; ++p) for (int h = 0; h < nquery; ++h) {
        const int pos = positions[p], kv = h / (nquery/nkv);
        if (pos < 0 || pos >= nt) throw std::runtime_error("position out of range");
        const int first = window ? std::max(0, pos+1-window) : 0;
        const int history = pos-first;
        const float* original_q = queries.data() + (size_t(p)*nquery + h)*d;
        Vec native_q(d), q4(d);
        std::transform(original_q, original_q+d, native_q.begin(), bf16);
        const float q_peak = max_abs(native_q.data(), d), q_step = q_peak / 7;
        double q_mse=0, avg_scale=0;
        for (int j = 0; j < d; ++j) {
            q4[j] = std::copysign(magnitude(native_q[j], q_step)*q_step, native_q[j]);
            double e=double(native_q[j])-q4[j]; q_mse += e*e;
        }
        q_mse /= d;
        double q_norm = std::sqrt(dot(native_q.data(), native_q.data(), d));
        double peak_ratio = q_norm ? q_peak * std::sqrt(double(d)) / q_norm : 0;
        for (int t = first; t < pos; ++t) avg_scale += keys.scale[size_t(t)*nkv+kv];
        avg_scale = history ? avg_scale / history : 0;
        std::vector<double> ref_scores, ref_out;
        double ref_norm = 0;
        for (Route route : routes) {
            bool source = route.key == Source;
            const float* q = source ? original_q : (route.qbits==4 ? q4.data() : native_q.data());
            std::vector<double> scores(history+1);
            for (int t = first; t <= pos; ++t) {
                bool current = t == pos;
                const float* k = keys.data[current ? Source : route.key].data() + (size_t(t)*nkv+kv)*d;
                scores[t-first] = score_scale * dot(current ? original_q : q, k, d);
            }
            auto out = attend(scores, values, first, kv, nkv, d);
            if (source) {
                ref_scores = scores; ref_out = out;
                for (double a : out) ref_norm += a*a;
            }
            double score_sse=0, out_sse=0;
            for (size_t t=0; t<scores.size(); ++t) {
                double e=scores[t]-ref_scores[t]; score_sse += e*e;
            }
            for (int j=0; j<d; ++j) { double e=out[j]-ref_out[j]; out_sse += e*e; }
            const size_t fine_bytes = 4 + packed_bytes(d,3) + packed_bytes(d,1);
            size_t read_bytes = packed_bytes(d,route.bits);
            if (route.bits == 3) read_bytes += 4;
            if (route.bits == 4) read_bytes = std::string(route.coarse)=="standalone" ? 4+packed_bytes(d,4) : fine_bytes;
            size_t stored_bytes = std::string(route.coarse)=="standalone" ? read_bytes : fine_bytes;
            const char* qfmt = source ? "fp32" : (route.qbits==4 ? "int4" : "bf16");
            std::cout << labels << ',' << pos << ',' << h << ',' << kv << ',' << d << ',' << route.coarse << ','
                      << route.name << ',' << qfmt << ',' << route.bits << ',' << history*read_bytes << ','
                      << history*stored_bytes << ',' << out_sse << ',' << ref_norm << ',' << score_sse << ','
                      << scores.size() << ',' << q_mse << ',' << q_norm << ',' << peak_ratio << ',' << avg_scale << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::runtime_error("usage: replay.bin INPUT MODEL PROMPT SPLIT LAYER");
        std::string labels = csv_string(argv[2])+','+csv_string(argv[3])+','+csv_string(argv[4])+','+csv_string(argv[5]);
        replay(argv[1], labels);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
