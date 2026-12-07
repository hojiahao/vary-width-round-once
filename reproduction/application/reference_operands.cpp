#include "../exact.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <vector>

namespace fs=std::filesystem;
using u32=std::uint32_t;
using u64=std::uint64_t;
template<class T> void put(std::ostream& out,T x){out.write(reinterpret_cast<const char*>(&x),sizeof(x));}
int main(int argc,char** argv){
    if(argc<3){std::cerr<<"usage: reference_operands outdir INPUT.operands ...\n";return 1;}
    const fs::path dir=argv[1];fs::create_directories(dir);
    for(int f=2;f<argc;++f) {
        const fs::path path=argv[f], dest=dir/(path.stem().string()+".bin");
        std::ifstream in(path,std::ios::binary); in.exceptions(std::ios::badbit|std::ios::failbit);
        u32 m,n,k;
        for(u32* value:{&m,&n,&k}) in.read(reinterpret_cast<char*>(value),sizeof(u32));
        if(!m || !n || !k || fs::file_size(path)!=12+u64(m+n)*k*8) return 2;
        std::vector<double> a(u64(m)*k), bt(u64(n)*k);
        for(auto* vector:{&a,&bt}) in.read(reinterpret_cast<char*>(vector->data()),vector->size()*8);
        const u64 size=u64(m)*n;
        const u32 checks=std::min<u64>(512,size);
        std::mt19937_64 rng(0x519a8c3bULL+u64(m)*20399+n*97+k);
        std::uniform_int_distribution<u64> coord(0,size-1); std::set<u64> ids;
        while(ids.size()<checks) ids.insert(coord(rng));
        auto part=fs::path(dest.string()+".part");
        std::ofstream out(part,std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);
        for(auto x:{m,n,k,checks}) put(out,x);
        for(auto* v:{&a,&bt}) out.write(reinterpret_cast<const char*>(v->data()),v->size()*8);
        for(auto id:ids) {
            const auto ai=a.cbegin()+u64(id/n)*k, bi=bt.cbegin()+u64(id%n)*k;
            std::vector<double> row(ai,ai+k), col(bi,bi+k);
            put(out,id);put(out,exact::bits(exact::dot(row,col)));
        }
        out.close();fs::rename(part,dest);
        std::cout<<dest.filename().string()<<" "<<checks<<" reference points\n";
    }
}
