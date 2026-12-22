// Included after the mailbox and fused-bias helpers in each native profile.
int cpu_result_mode() {
    static int mode=[] {
        const char * text=std::getenv("MANA_ENGINE_EXPERT_RESULT_MODE");
        if(!text)return 1;
        char * end=nullptr;long value=std::strtol(text,&end,10);
        if(end==text||*end||value<0||value>1)throw std::runtime_error("expert result mode must be 0 or 1");
        return int(value);
    }();
    return mode;
}

__global__ void merge_mapped(float*dst,const float*src,const int*positions,int hidden,int routed,int rank_stride,int token_stride,fused_bias bias){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=routed*hidden)return;
 int e=i/hidden,r=i%hidden,p;
 asm volatile("ld.global.cv.s32 %0, [%1];":"=r"(p):"l"(positions+e));
 if(p>=0&&p<routed){float value;asm volatile("ld.global.cv.f32 %0, [%1];":"=f"(value):"l"(src+i));
  dst[(p/MANA_ENGINE41_ROUTED_EXPERTS)*token_stride+(p%MANA_ENGINE41_ROUTED_EXPERTS)*rank_stride+r]=with_bias(value,p,r,bias);
 }
}

__global__ void merge_mapped_rows(float*dst,const float*src,const int*positions,int hidden,int routed,int rank_stride,int token_stride,fused_bias bias){
    __shared__ int position;
    if(threadIdx.x==0){
        asm volatile("ld.global.cv.s32 %0, [%1];":"=r"(position):"l"(positions+blockIdx.x));
    }
    __syncthreads();
    const int p=position;
    if(p<0||p>=routed)return;
    for(int r=threadIdx.x;r<hidden;r+=blockDim.x){
        float value;
        asm volatile("ld.global.cv.f32 %0, [%1];":"=f"(value):"l"(src+blockIdx.x*hidden+r));
        dst[(p/MANA_ENGINE41_ROUTED_EXPERTS)*token_stride+(p%MANA_ENGINE41_ROUTED_EXPERTS)*rank_stride+r]=with_bias(value,p,r,bias);
    }
}
