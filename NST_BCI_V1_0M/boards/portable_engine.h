#pragma once
#include <stdint.h>
#ifdef __AVR__
#include <avr/pgmspace.h>
#define NST_FLASH PROGMEM
inline uint16_t nst_u16(const uint16_t*p){return pgm_read_word(p);}
inline int32_t nst_i32(const int32_t*p){return (int32_t)pgm_read_dword(p);}
inline int8_t nst_i8(const int8_t*p){return (int8_t)pgm_read_byte(p);}
inline uint8_t nst_u8(const uint8_t*p){return pgm_read_byte(p);}
#else
#define NST_FLASH
inline uint16_t nst_u16(const uint16_t*p){return *p;}
inline int32_t nst_i32(const int32_t*p){return *p;}
inline int8_t nst_i8(const int8_t*p){return *p;}
inline uint8_t nst_u8(const uint8_t*p){return *p;}
#endif
inline int64_t nst_round(int64_t v,uint16_t s){
 if(!s)return v;
 uint64_t u=v<0?(uint64_t)(-v):(uint64_t)v,q=u>>s,r=u&(((uint64_t)1<<s)-1),h=(uint64_t)1<<(s-1);
 if(r>h||(r==h&&(q&1)))++q;
 return v<0?-(int64_t)q:(int64_t)q;
}
inline int32_t nst_avg(int32_t v,uint16_t d){
 uint32_t u=v<0?(uint32_t)(-(int64_t)v):(uint32_t)v,q=u/d,r=u%d;
 if(2*r>d||(2*r==d&&(q&1)))++q;
 return (int32_t)(v<0?-(int64_t)q:q);
}
// Only compiler-generated, bounded programs. Caller owns workspace.
inline uint8_t nst_run(const uint16_t*ops,const int32_t*constants,const int8_t*input,int32_t*mem,
 uint16_t N,uint16_t RAM,uint16_t ROM,uint16_t K,uint16_t base){
 for(uint16_t i=0;i<RAM;i++)mem[i]=i<N?nst_i8(input+i):0;
 int32_t acc=0;
 for(uint16_t pc=0;pc<ROM;pc++){
  const uint16_t *p=ops+4*(uint32_t)pc;
  uint16_t op=nst_u16(p),a=nst_u16(p+1),b=nst_u16(p+2),c=nst_u16(p+3);
  int64_t z;uint32_t packed;
  switch(op){
  case 1:acc=nst_i32(constants+a);break;
  case 2:acc=(int32_t)((int64_t)acc+(int64_t)mem[a]*nst_i32(constants+b));break;
  case 3:z=nst_round((int64_t)acc*nst_i32(constants+b),c);mem[a]=z<0?0:z>127?127:(int32_t)z;break;
  case 4:mem[a]=nst_avg(acc,b);break;
  case 5:if(mem[a]>acc)acc=mem[a];break;
  case 6:packed=(uint32_t)nst_i32(constants+c);z=nst_round((int64_t)mem[a]*(packed>>16),15)+acc;
    mem[b]=z>=(packed&65535)?1:0;mem[a]=mem[b]?0:(int32_t)z;break;
  case 7:mem[a]+=mem[b];break;
  case 8:mem[a]=acc;break;
  case 9:break;
  case 10:acc=(int32_t)nst_round((int64_t)acc*nst_i32(constants+b),c);break;
  default:return 255;
  }
 }
 uint8_t best=0;for(uint16_t i=1;i<K;i++)if(mem[base+i]>mem[base+best])best=(uint8_t)i;
 return best;
}
