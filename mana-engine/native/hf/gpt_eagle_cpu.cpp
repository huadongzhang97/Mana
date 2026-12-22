// Multi-token MXFP4 experts. Reuse the existing projection rounding and
// reduction order; decode each weight block once for up to four routed rows.
#include "cpu.cpp"
#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <memory>
#include <stdexcept>

namespace eagle_cpu {
static inline void project(const Matrix& m,int row,const float* x,int stride,int count,float* out) {
    switch(count) {
    case 1:out[0]=projection(m,row,x);break;
    case 2:projection_rows<2>(m,row,x,stride,2,out);break;
    case 3:projection_rows<3>(m,row,x,stride,3,out);break;
    case 4:projection_rows<4>(m,row,x,stride,4,out);break;
    }
}

struct Group {
    Matrix matrices[3];
    int count=0, destinations[8]{};
    std::vector<float> x, activation;
};
struct Pool {
    int threads, hidden, intermediate, topk;
    float limit;
    std::vector<std::thread> workers;
    std::vector<Group> groups;
    std::mutex wake_mutex, run_mutex;
    std::condition_variable wake;
    uint64_t generation=0;
    bool stop=false;
    alignas(64) std::atomic<int> gate_done{0};
    alignas(64) std::atomic<int> down_done{0};
    alignas(64) std::atomic<int> gate_next{0};
    alignas(64) std::atomic<int> down_next{0};
    std::atomic<int> failed{0};
    uint16_t* output=nullptr;
    unsigned mxcsr=0x1f80;

    Pool(int t,int h,int f,int k,float l):threads(t),hidden(h),intermediate(f),topk(k),limit(l) {
        try {
            for(int i=1;i<threads;i++)workers.emplace_back([this,i]{ worker(i); });
        } catch(...) {
            {std::lock_guard<std::mutex> lock(wake_mutex);stop=true;}
            wake.notify_all();
            for(auto& w:workers)w.join();
            throw;
        }
    }
    ~Pool() {
        {std::lock_guard<std::mutex> lock(wake_mutex);stop=true;}
        wake.notify_all();
        for(auto& w:workers)w.join();
    }
    static void wait_count(std::atomic<int>& counter,int count) {
        unsigned spins=0;
        while(counter.load(std::memory_order_acquire)!=count) {
            _mm_pause();
            if(++spins==4096){std::this_thread::yield();spins=0;}
        }
    }
    void phase(int id,bool gate) {
        const int width=gate?intermediate:hidden;
        const int total=int(groups.size())*width;
        auto& next=gate?gate_next:down_next;
        for(;;) {
        const int begin=next.fetch_add(64,std::memory_order_relaxed);
        if(begin>=total)break;
        const int end=std::min(begin+64,total);
        for(int job=begin;job<end;job++) {
            Group& g=groups[job/width];const int row=job%width;
            for(int first=0;first<g.count;first+=4) {
                const int n=std::min(4,g.count-first);
                float a[4],b[4];
                if(gate) {
                    const float* x=g.x.data()+size_t(first)*hidden;
                    project(g.matrices[0],2*row,x,hidden,n,a);
                    project(g.matrices[1],2*row+1,x,hidden,n,b);
                    for(int i=0;i<n;i++)g.activation[size_t(first+i)*intermediate+row]=
                        activation(a[i],b[i],0,limit);
                } else {
                    project(g.matrices[2],row,g.activation.data()+size_t(first)*intermediate,
                                    intermediate,n,a);
                    for(int i=0;i<n;i++)output[size_t(g.destinations[first+i])*hidden+row]=to_bf16(a[i]);
                }
            }
        }
    }
    }
    void participate(int id) noexcept {
        const unsigned previous=_mm_getcsr();_mm_setcsr(mxcsr);
        try {phase(id,true);} catch(...) {failed.store(1);}
        gate_done.fetch_add(1,std::memory_order_release);wait_count(gate_done,threads);
        if(!failed.load())try {phase(id,false);} catch(...) {failed.store(1);}
        _mm_setcsr(previous);
        down_done.fetch_add(1,std::memory_order_release);
    }
    void worker(int id) {
        uint64_t seen=0;
        for(;;) {
            {std::unique_lock<std::mutex> lock(wake_mutex);
             wake.wait(lock,[&]{return stop||generation!=seen;});
             if(stop)return;
             seen=generation;}
            participate(id);
        }
    }
    int run(const uint64_t* cpu,const uint64_t* gpu,int experts,
            const int64_t* routes,const uint16_t* input,int n,uint16_t* out,
            uint64_t* counts) {
        std::unique_lock<std::mutex> serial(run_mutex,std::try_to_lock);
        if(!serial.owns_lock())return 2;
        if(!cpu||!gpu||!routes||!input||!out||!counts||n<1||n>8||experts<topk)return 1;
        groups.clear();
        std::vector<int> lookup(experts,-1);
        counts[0]=counts[1]=counts[2]=0;
        for(int row=0;row<n;row++)for(int rank=0;rank<topk;rank++) {
            const int64_t e=routes[row*topk+rank];
            if(e<0||e>=experts)return 3;
            for(int j=0;j<rank;j++)if(routes[row*topk+j]==e)return 3;
            if(gpu[e*9]){++counts[1];continue;}
            if(!cpu[e*9])return 4; // missing host descriptor, no work submitted
            ++counts[0];
            int at=lookup[e];
            if(at<0) {
                at=int(groups.size());lookup[e]=at;groups.emplace_back();
                Group& g=groups.back();
                for(int part=0;part<3;part++) {
                    const uint64_t* p=cpu+e*9+part*3;
                    if(!p[0]||!p[1])return 1;
                    g.matrices[part]={reinterpret_cast<const uint8_t*>(p[0]),
                        reinterpret_cast<const void*>(p[1]),reinterpret_cast<const uint16_t*>(p[2]),
                        part==2?hidden:2*intermediate,part==2?intermediate:hidden,4};
                }
            }
            Group& g=groups[at];
            g.destinations[g.count++]=row*topk+rank;
            const size_t start=g.x.size();g.x.resize(start+hidden);
            for(int col=0;col<hidden;col++)g.x[start+col]=from_bf16(input[size_t(row)*hidden+col]);
        }
        counts[2]=groups.size();
        if(groups.empty())return 0;
        for(auto& g:groups)g.activation.resize(size_t(g.count)*intermediate);
        output=out;mxcsr=_mm_getcsr();
        gate_done.store(0);down_done.store(0);gate_next.store(0);down_next.store(0);failed.store(0);
        {std::lock_guard<std::mutex> lock(wake_mutex);++generation;}
        wake.notify_all();participate(0);wait_count(down_done,threads);
        return failed.load()?5:0;
    }
};
}
API void* eagle_cpu_create(int threads,int hidden,int intermediate,int topk,float limit) {
    if(!hf_cpu_supported()||threads<1||threads>128||hidden<1||hidden%32||
       intermediate<1||intermediate%32||topk<1||topk>16||!std::isfinite(limit)||limit<=0)return nullptr;
    try{return new eagle_cpu::Pool(threads,hidden,intermediate,topk,limit);}catch(...){return nullptr;}
}
API int eagle_cpu_run(void* ctx,const uint64_t* cpu,const uint64_t* gpu,int experts,
        const int64_t* routes,const uint16_t* input,int n,uint16_t* output,uint64_t* counts) {
    if(!ctx)return 1;
    try{return static_cast<eagle_cpu::Pool*>(ctx)->run(cpu,gpu,experts,routes,input,n,output,counts);}
    catch(...){return 5;}
}
API void eagle_cpu_destroy(void* ctx){delete static_cast<eagle_cpu::Pool*>(ctx);}
