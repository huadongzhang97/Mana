// Single-query F32 GQA: bounded split tiles and stable softmax combination.
constexpr int TILE=128;
__global__ void split_attention(const float* q,const float* k,const float* v,float* partial,
        int heads,int kh,int dim,int seen,int capacity,int parts){
    const int head=blockIdx.x,part=blockIdx.y,tid=threadIdx.x,lane=tid%32,warp=tid/32;
    const int kvhead=head/(heads/kh),begin=part*TILE;
    __shared__ float scores[TILE],reduce[TILE];
    for(int row=warp;row<TILE;row+=4){
        float dot=0;const int pos=begin+row;
        if(pos<seen)for(int col=lane;col<dim;col+=32)
            dot=fmaf(q[head*dim+col],k[((int64_t)kvhead*capacity+pos)*dim+col],dot);
        for(int offset=16;offset;offset/=2)dot+=__shfl_down_sync(0xffffffff,dot,offset);
        if(!lane)scores[row]=pos<seen?dot*rsqrtf(float(dim)):-INFINITY;
    }
    __syncthreads();reduce[tid]=scores[tid];__syncthreads();
    for(int step=64;step;step/=2){if(tid<step)reduce[tid]=fmaxf(reduce[tid],reduce[tid+step]);__syncthreads();}
    const float maximum=reduce[0];__syncthreads();const float weight=expf(scores[tid]-maximum);
    scores[tid]=weight;reduce[tid]=weight;__syncthreads();
    for(int step=64;step;step/=2){if(tid<step)reduce[tid]+=reduce[tid+step];__syncthreads();}
    const int64_t base=((int64_t)head*parts+part)*(dim+2);
    if(tid==0){partial[base+dim]=maximum;partial[base+dim+1]=reduce[0];}
    for(int col=tid;col<dim;col+=128){
        float value=0;
        for(int row=0;row<TILE&&begin+row<seen;row++)value=fmaf(scores[row],v[((int64_t)kvhead*capacity+begin+row)*dim+col],value);
        partial[base+col]=value;
    }
}
__global__ void combine_attention(const float* partial,float* output,int dim,int parts){
    const int head=blockIdx.x,col=threadIdx.x;
    extern __shared__ float shared[];
    float* factors=shared;float* reduction=shared+parts;
    float maximum=-INFINITY;
    for(int part=col;part<parts;part+=256)maximum=fmaxf(maximum,partial[((int64_t)head*parts+part)*(dim+2)+dim]);
    reduction[col]=maximum;__syncthreads();
    for(int step=128;step;step/=2){if(col<step)reduction[col]=fmaxf(reduction[col],reduction[col+step]);__syncthreads();}
    maximum=reduction[0];__syncthreads();
    float sum=0;
    for(int part=col;part<parts;part+=256){
        int64_t base=((int64_t)head*parts+part)*(dim+2);float factor=expf(partial[base+dim]-maximum);
        factors[part]=factor;sum=fmaf(factor,partial[base+dim+1],sum);
    }
    reduction[col]=sum;__syncthreads();
    for(int step=128;step;step/=2){if(col<step)reduction[col]+=reduction[col+step];__syncthreads();}
    if(col<dim){
        float value=0;
        for(int part=0;part<parts;part++)value=fmaf(factors[part],partial[((int64_t)head*parts+part)*(dim+2)+col],value);
        output[head*dim+col]=value/reduction[0];
    }
}
API int tm_f32_attention(const void* q,const void* k,const void* v,void* partial,void* out,
        int heads,int kh,int dim,int seen,int capacity,void* stream){
    if(heads<=0||kh<=0||heads%kh||dim<=0||dim>256||seen<=0||seen>capacity||seen>1048576)return 1;
    int parts=(seen+TILE-1)/TILE;auto st=(cudaStream_t)stream;
    split_attention<<<dim3(heads,parts),128,0,st>>>((const float*)q,(const float*)k,(const float*)v,(float*)partial,heads,kh,dim,seen,capacity,parts);
    combine_attention<<<heads,256,(parts+256)*sizeof(float),st>>>((const float*)partial,(float*)out,dim,parts);
    return int(cudaGetLastError());
}
