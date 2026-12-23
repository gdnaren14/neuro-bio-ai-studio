#include "model_data.h"
#include <cstdio>
static int32_t workspace[NST_RAM];
int main(){
 for(unsigned i=0;i<NST_V;i++){
  uint8_t cls=nst_run(program_data,constant_data,input_data+i*NST_N,workspace,NST_N,NST_RAM,NST_ROM,NST_K,NST_SCOREBASE);
  if(cls!=nst_u8(expected_class+i))return 1;
  for(unsigned j=0;j<NST_K;j++)if(workspace[NST_SCOREBASE+j]!=nst_i32(expected_scores+i*NST_K+j))return 2;
 }
 std::printf("PASS portable C++ vectors=%d scores=%d\n",NST_V,NST_V*NST_K);return 0;
}
