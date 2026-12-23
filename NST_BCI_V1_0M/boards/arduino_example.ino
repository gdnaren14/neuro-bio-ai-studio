#include "model_data.h"
#if defined(__AVR_ATmega328P__)
static_assert(NST_RAM*4<=1024,"Uno SRAM model budget exceeded");
static_assert(NST_ROM*8+NST_COEFF*4+NST_V*(NST_N+4*NST_K+1)<=20000,"Uno flash model data budget exceeded");
#endif
static int32_t workspace[NST_RAM];
void setup(){
 Serial.begin(115200);
 unsigned failures=0;
 for(unsigned i=0;i<NST_V;i++){
  uint8_t cls=nst_run(program_data,constant_data,input_data+(uint32_t)i*NST_N,workspace,NST_N,NST_RAM,NST_ROM,NST_K,NST_SCOREBASE);
  bool ok=cls==nst_u8(expected_class+i);
  for(unsigned j=0;j<NST_K;j++)ok&=workspace[NST_SCOREBASE+j]==nst_i32(expected_scores+(uint32_t)i*NST_K+j);
  failures+=!ok;Serial.print(i);Serial.print(": ");Serial.println(ok?"PASS":"FAIL");
 }
 Serial.print("Failures: ");Serial.println(failures);
}
void loop(){}
