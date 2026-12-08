#pragma once
// BLAKE2b-64, R38Engram-v1 personalization; explicit LE encoding.
// Consume the exact N01 canonical JSON bytes (UTF-8); no token text normalization here.
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace r38_engram {
using u64=std::uint64_t;
constexpr u64 iv[8]={0x6a09e667f3bcc908ULL,0xbb67ae8584caa73bULL,0x3c6ef372fe94f82bULL,0xa54ff53a5f1d36f1ULL,0x510e527fade682d1ULL,0x9b05688c2b3e6c1fULL,0x1f83d9abfb41bd6bULL,0x5be0cd19137e2179ULL};
constexpr unsigned s[12][16]={
{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},{14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
{11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},{7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
{9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},{2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
{12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},{13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
{6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},{10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},
{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},{14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3}};
inline u64 load(const unsigned char*p){u64 n=0;for(unsigned i=0;i<8;i++)n|=u64(p[i])<<(8*i);return n;}
inline u64 rot(u64 x,unsigned n){return (x>>n)|(x<<(64-n));}
inline void mix(u64&a,u64&b,u64&c,u64&d,u64 x,u64 y){
 a=a+b+x;d=rot(d^a,32);c+=d;b=rot(b^c,24);a=a+b+y;d=rot(d^a,16);c+=d;b=rot(b^c,63);
}
inline u64 digest(const std::string& data){
 u64 h[8];for(int i=0;i<8;i++)h[i]=iv[i];
 unsigned char params[64]={8,0,1,1};std::memcpy(params+48,"R38Engram-v1",12);
 for(int i=0;i<8;i++)h[i]^=load(params+8*i);
 size_t offset=0;
 do {
  unsigned char block[128]={};size_t n=data.size()-offset;if(n>128)n=128;
  std::memcpy(block,data.data()+offset,n);offset+=n;
  u64 m[16],v[16];for(int i=0;i<16;i++)m[i]=load(block+8*i);
  for(int i=0;i<8;i++){v[i]=h[i];v[i+8]=iv[i];}
  v[12]^=u64(offset);if(offset==data.size())v[14]=~v[14];
  for(int r=0;r<12;r++){const auto*q=s[r];
   mix(v[0],v[4],v[8],v[12],m[q[0]],m[q[1]]);mix(v[1],v[5],v[9],v[13],m[q[2]],m[q[3]]);
   mix(v[2],v[6],v[10],v[14],m[q[4]],m[q[5]]);mix(v[3],v[7],v[11],v[15],m[q[6]],m[q[7]]);
   mix(v[0],v[5],v[10],v[15],m[q[8]],m[q[9]]);mix(v[1],v[6],v[11],v[12],m[q[10]],m[q[11]]);
   mix(v[2],v[7],v[8],v[13],m[q[12]],m[q[13]]);mix(v[3],v[4],v[9],v[14],m[q[14]],m[q[15]]);
  }
  for(int i=0;i<8;i++)h[i]^=v[i]^v[i+8];
 }while(offset<data.size());
 return h[0];
}
inline std::string quote(const std::string& x){
 const char* hex="0123456789abcdef";std::string out="\"";
 for(unsigned char c:x){
  switch(c){case '"':out+="\\\"";break;case '\\':out+="\\\\";break;case '\b':out+="\\b";break;case '\f':out+="\\f";break;case '\n':out+="\\n";break;case '\r':out+="\\r";break;case '\t':out+="\\t";break;
  default:if(c<32){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}else out+=char(c);}
 }
 return out+"\"";
}
inline unsigned index(const std::vector<std::string>& key,unsigned n,unsigned head){
 if((n!=2&&n!=3)||key.size()!=n||head>1)throw std::invalid_argument("layout");
 std::string x="["+std::to_string(n)+","+std::to_string(head)+",[";
 for(unsigned i=0;i<n;i++){if(i)x+=",";x+=quote(key[i]);}x+="]]";
 unsigned rows=n==2?8192:32768,offset=n==2?0:16384;
 return offset+head*rows+digest(x)%rows;
}
}
