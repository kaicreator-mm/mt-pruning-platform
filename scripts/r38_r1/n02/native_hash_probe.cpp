#include "native_hash.hpp"
#include <iostream>
#include <sstream>
static std::string unhex(const std::string&s){
 std::string out; if(s.size()%2)throw std::runtime_error("hex");
 for(size_t i=0;i<s.size();i+=2)out+=char(std::stoul(s.substr(i,2),nullptr,16));return out;
}
int main(){unsigned n,h;while(std::cin>>n>>h){std::vector<std::string> k;for(unsigned i=0;i<n;i++){std::string x;if(!(std::cin>>x))return 1;k.push_back(unhex(x));}std::cout<<r38_engram::index(k,n,h)<<"\n";}}
