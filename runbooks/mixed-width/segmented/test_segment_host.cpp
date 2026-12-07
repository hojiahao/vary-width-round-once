#include "segment_host.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <iostream>
#include <random>
#include <vector>

using boost::multiprecision::cpp_int;
using ozsegment::Magnitude;

cpp_int integer(Magnitude value) { return cpp_int(value.mantissa) << value.shift; }

void require(bool value) {
    if (!value) throw std::runtime_error("segment bound differs from arbitrary precision reference");
}

int main() {
    unsigned products[55][11]{};
    std::vector<cpp_int> basis{1};
    for (int p=251; p>=2; --p) {
        bool prime=true;
        for (int j=2; j*j<=p; ++j) if (p%j==0) prime=false;
        if (!prime) continue;
        basis.push_back(basis.back()*p);
        cpp_int value=basis.back();
        for (auto& word : products[basis.size()-1]) {
            word=static_cast<unsigned>(value & 0xffffffffu);
            value >>= 32;
        }
    }
    require(basis.size()==55);
    require(ozsegment::scaled(1,-1074).mantissa==1);
    require(ozsegment::scaled(1,-1074).shift==0);
    require(ozsegment::scaled(0x3ff0000000000000ULL,-40).shift==40);
    require(!ozsegment::scaled(0,0).mantissa);
    std::mt19937_64 rng(70001217);
    const auto mask = (1ULL<<53)-1;
    constexpr int trials=50000;
    for (int t=0; t<trials; ++t) {
        const int k= t%7==0 ? 2000000000 : int(1+rng()%100000);
        const int segments=std::min(16,k);
        std::vector<Magnitude> left(segments),right(segments);
        cpp_int bound=0;
        for (int i=0; i<segments; ++i) {
            auto generate=[&]() -> Magnitude {
                const auto sig = (rng() & mask) | 1;
                const unsigned max_shift=t%3==0 ? 16 : (t%3==1 ? 100 : 2100);
                return {t%5==0 || rng()%4==0 ? 0 : sig, int(rng()%max_shift)};
            };
            auto a=left[i]=generate(), b=right[i]=generate();
            require(ozsegment::less(a,b)==(integer(a)<integer(b)));
            const int length=ozsegment::boundary(i+1,k,segments)-ozsegment::boundary(i,k,segments);
            bound+=2*length*integer(a)*integer(b);
        }
        int expected=-1;
        if (bound==0) expected=0;
        else if (static_cast<std::int64_t>(k)*125*125<=std::numeric_limits<int>::max()) {
            for (std::size_t i=1; i<basis.size(); ++i)
                if (basis[i]>bound) { expected=static_cast<int>(i);break; }
        }
        require(expected==ozsegment::channels(left.data(),right.data(),segments,k,products));
    }
    // Exact equality with a capacity must advance, even for a nonstandard toy basis.
    const unsigned toy[3][2]={{1,0},{14,0},{15,0}};
    Magnitude one{1,0};
    require(ozsegment::channels(&one,&one,1,7,toy)==2);
    std::cout<<"segment planner matched arbitrary-precision integers in "<<trials<<" seeded cases\n";
}
