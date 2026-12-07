// Audit for packed GEMM cases: four uint32 header fields m,n,k,witnesses,
// then row-major binary64 A and B-transpose, then (uint64 index,bits) witnesses.
#include "residue.hpp"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
using exact::cpp_int;
using Clock = std::chrono::steady_clock;
using U64 = std::uint64_t;
namespace fs = std::filesystem;

struct Input {
    int rows, cols, k;
    std::vector<double> left, right;
    std::vector<std::array<U64,2>> witnesses;
};
template<class T> void read(std::istream& in, T* dst, std::size_t count) {
    in.read(reinterpret_cast<char*>(dst), count * sizeof(T));
    if (!in) throw std::runtime_error("truncated capture");
}
Input load(const fs::path& path) {
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1) throw std::runtime_error("little-endian host required");
    std::ifstream in(path, std::ios::binary);
    std::array<std::uint32_t,4> h{};
    read(in,h.data(),h.size());
    const auto [m,n,k,nw] = h;
    if (!m || !n || !k || std::max({m,n,k}) > INT_MAX) throw std::runtime_error("invalid matrix dimensions");
    const cpp_int size = 16 + 8*(cpp_int(m)+n)*k + cpp_int(16)*nw;
    if (size != fs::file_size(path)) throw std::runtime_error("wrong capture length");
    Input x{static_cast<int>(m),static_cast<int>(n),static_cast<int>(k),{},{},{}};
    x.left.resize(std::size_t(m)*k);
    x.right.resize(std::size_t(n)*k);
    x.witnesses.resize(nw);
    read(in,x.left.data(),x.left.size());
    read(in,x.right.data(),x.right.size());
    for (auto& w:x.witnesses) read(in,w.data(),2);
    return x;
}
using Profile = std::vector<residue::Profile>;
Profile profile(const std::vector<double>& side, int k) {
    Profile out;
    for (std::size_t i=0; i<side.size(); i+=k) out.push_back(residue::profile(side.data()+i,k,1));
    return out;
}

struct Group {
    int width=0, entries=0;
    std::vector<cpp_int> maxima;
};
using Groups = std::map<int,Group>;
Groups partition(const Profile& p, int bin, int segments) {
    Groups out;
    for (const auto& row:p) {
        auto& g=out[bin ? (row.bits+bin-1)/bin : 0];
        ++g.entries;
        g.width=std::max(g.width,row.bits);
        if (g.maxima.empty()) g.maxima.resize(segments);
    }
    return out;
}
cpp_int scaled_magnitude(U64 word, int scale) {
    const auto v=exact::decompose(exact::from_bits(word));
    cpp_int mag=v.significand;
    if (v.exponent >= scale) mag <<= v.exponent-scale;
    else mag >>= scale-v.exponent;
    return mag;
}

// Maximum of the *scaled* magnitudes from all rows in the same group.
// Every row keeps its own exact binary scale, also used by the GPU packer.
void scan_segments(Groups& groups, const std::vector<double>& side, const Profile& p,
                   int k, int bin, int segments) {
    for (std::size_t i=0; i<p.size(); ++i) {
        auto& group=groups.at(bin ? (p[i].bits+bin-1)/bin : 0);
        const double* row=side.data()+i*k;
        int start=0;
        for (int s=0; s<segments; ++s) {
            const int stop=static_cast<int>(std::int64_t(s+1)*k/segments);
            U64 maxword=0;
            for (int j=start; j<stop; ++j) maxword=std::max(maxword,exact::bits(row[j]) & ~exact::sign_mask);
            cpp_int scaled=scaled_magnitude(maxword,p[i].scale);
            if (scaled>group.maxima[s]) group.maxima[s]=std::move(scaled);
            start=stop;
        }
    }
}
cpp_int bound(const Group& a,const Group& b,int k,int segments) {
    cpp_int upper=0;
    int start=0;
    for (int s=0; s<segments; ++s) {
        const int stop=static_cast<int>(std::int64_t(s+1)*k/segments);
        upper+=(stop-start)*a.maxima[s]*b.maxima[s];
        start=stop;
    }
    return upper;
}
int count_channels(const cpp_int& bound, int k) {
    if (bound==0) return 0;
    if (std::int64_t(k)*125*125 > INT_MAX) return -1;
    const auto& products=residue::moduli().product;
    auto pos=std::upper_bound(products.begin(),products.end(),2*bound);
    return pos==products.end() ? -1 : static_cast<int>(pos-products.begin());
}
int baseline_channels(const Group& a,const Group& b,int k) {
    if (a.width && b.width && std::int64_t(k)*125*125>INT_MAX) return -1;
    return residue::channels(a.width,b.width,k);
}
double ms(Clock::time_point begin,Clock::time_point end) {
    return std::chrono::duration<double,std::milli>(end-begin).count();
}
struct Rect {
    int rkey,ckey,m,n,baseline,q;
    cpp_int upper;
};

void run(const fs::path& path,const fs::path& dir,int repetitions) {
    const auto x=load(path);
    const auto stem=path.stem().string();
    std::ofstream blocks(dir/(stem+"-blocks.csv")), times(dir/(stem+"-times.csv")), checks(dir/(stem+"-checks.csv"));
    for (auto* f:{&blocks,&times,&checks}) f->exceptions(std::ios::badbit|std::ios::failbit);
    blocks<<"call,bin,segments,row_bin,col_bin,rows,cols,k,baseline_q,segmented_q,segmented_abs_bound\n";
    times<<"call,rep,bin,segments,profile_ms,classic_plan_ms,extra_scan_ms,segmented_plan_ms\n"<<std::setprecision(10);
    checks<<"index,reference_bits,exact_bits\n";
    for (const auto& w:x.witnesses) {
        if (w[0] >= U64(x.rows)*x.cols) throw std::runtime_error("invalid witness index");
        const auto a=x.left.begin()+(w[0]/x.cols)*x.k;
        const auto b=x.right.begin()+(w[0]%x.cols)*x.k;
        const auto v=exact::bits(exact::dot({a,a+x.k},{b,b+x.k}));
        checks<<w[0]<<','<<w[1]<<','<<v<<'\n';
        if (v!=w[1]) throw std::runtime_error("exact-dot witness mismatch");
    }
    std::set<int> segcounts;
    for(int s:{1,4,16,64}) segcounts.insert(std::min(s,x.k));
    for(int rep=0; rep<repetitions; ++rep) {
        auto t0=Clock::now();
        auto left=profile(x.left,x.k),right=profile(x.right,x.k);
        auto t1=Clock::now();
        for(int bin:{0,8,32}) {
            auto s0=Clock::now();
            auto lbase=partition(left,bin,0),rbase=partition(right,bin,0);
            std::vector<int> classic;
            for(const auto& l:lbase) for(const auto& r:rbase)
                classic.push_back(baseline_channels(l.second,r.second,x.k));
            auto s1=Clock::now();
            for(int segments:segcounts) {
                auto y0=Clock::now();
                auto lg=partition(left,bin,segments),rg=partition(right,bin,segments);
                scan_segments(lg,x.left,left,x.k,bin,segments);
                scan_segments(rg,x.right,right,x.k,bin,segments);
                auto y1=Clock::now();
                std::vector<Rect> rows;
                for(const auto& [lk,l]:lg) for(const auto& [rk,r]:rg) {
                    cpp_int upper=bound(l,r,x.k,segments);
                    const int q=count_channels(upper,x.k);
                    const int old=classic[rows.size()];
                    if (old>=0 && (q<0 || q>old)) throw std::logic_error("invalid bound order");
                    rows.push_back({lk,rk,l.entries,r.entries,old,q,std::move(upper)});
                }
                auto y2=Clock::now();
                if(rep==0) for(const auto& row:rows) {
                    blocks<<stem<<','<<bin<<','<<segments<<','<<row.rkey<<','<<row.ckey<<','<<row.m<<','
                          <<row.n<<','<<x.k<<','<<row.baseline<<','<<row.q<<','<<row.upper<<'\n';
                }
                times<<stem<<','<<rep<<','<<bin<<','<<segments<<','<<ms(t0,t1)<<','<<ms(s0,s1)
                     <<','<<ms(y0,y1)<<','<<ms(y1,y2)<<'\n';
            }
        }
    }
}
void self_test() {
    const std::vector<double> left={0x1p40,1},right={1,0x1p40};
    auto p=profile(left,2),r=profile(right,2);
    auto a=partition(p,32,2),b=partition(r,32,2);
    scan_segments(a,left,p,2,32,2);
    scan_segments(b,right,r,2,32,2);
    auto upper=bound(a.begin()->second,b.begin()->second,2,2);
    if(upper!=(cpp_int(1)<<41) || count_channels(upper,2)>=residue::channels(41,41,2))
        throw std::logic_error("anti-aligned peak regression");
    if(count_channels(125,1)!=1 || count_channels(126,1)!=2 || count_channels(0,1)!=0 ||
       count_channels(100,140000)!=-1 || count_channels(cpp_int(1)<<336,1)!=-1)
        throw std::logic_error("channel and accumulator boundaries");
    const auto sub=std::numeric_limits<double>::denorm_min();
    const std::vector<double> values={-sub,sub,0.,0.5,-0.5,0.,0.,1.,0.};
    auto info=profile(values,3);
    auto groups=partition(info,0,3);
    scan_segments(groups,values,info,3,0,3);
    auto& g=groups.begin()->second;
    if(g.maxima!=std::vector<cpp_int>{1,1,0} || bound(g,g,3,3)!=2)
        throw std::logic_error("subnormal and row specific scaling");
    std::cout<<"segment self-test passed\n";
}
int main(int argc,char** argv) try {
    if(argc==2 && std::string(argv[1])=="--self-test") {self_test();return 0;}
    if(argc!=4) throw std::runtime_error("usage: segmented_bound CASE.bin OUTPUT-DIR REPETITIONS");
    int repetitions=std::stoi(argv[3]);
    if(repetitions<=0) throw std::runtime_error("repetitions must be positive");
    fs::create_directories(argv[2]);
    run(argv[1],argv[2],repetitions);
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
