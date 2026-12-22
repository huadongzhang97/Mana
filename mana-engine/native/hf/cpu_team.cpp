// Product CPU row scheduler. The common projection arithmetic is shared below.
#define hf_cpu_ffn hf_cpu_ffn_reference
#include "cpu.cpp"
#undef hf_cpu_ffn

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <algorithm>
#include <system_error>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__linux__)
#include <cerrno>
#include <climits>
#include <fstream>
#include <sched.h>
#include <set>
#include <string>
#endif

namespace team_candidate {
using Clock=std::chrono::steady_clock;
static uint64_t ns(Clock::time_point start) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
struct Options { int enabled=1,pin=0,dynamic=0,chunk=64,diagnostics=0; };
struct alignas(64) Counter { std::atomic<int> value{0}; };
struct Job {
    Matrix matrices[16][3];
    const float* x=nullptr;float* act=nullptr;uint16_t* out=nullptr;
    int experts=0,hidden=0,middle=0,threads=0,architecture=0;
    float limit=7.f;bool dynamic=false,diagnostics=false;int chunk=64;unsigned mxcsr=0x1f80;
    Counter gate_done,down_done,gate_next,down_next;
    std::atomic<int> error{0};
    // One distinct writer per participant. Aggregate only after down_done acquire.
    struct alignas(64) Timing { uint64_t gate=0,down=0; };
    std::vector<Timing> timing;
};

#ifdef __linux__
using CoreTarget=int;
constexpr CoreTarget unpinned=-1;

struct FreeCpuSet { void operator()(cpu_set_t* p) const { CPU_FREE(p); } };
struct CpuSet {
    size_t bytes;
    std::unique_ptr<cpu_set_t,FreeCpuSet> bits;
    explicit CpuSet(int count):bytes(CPU_ALLOC_SIZE(count)),bits(CPU_ALLOC(count)) {
        if(!bits)throw std::bad_alloc();
        CPU_ZERO_S(bytes,bits.get());
    }
};
static CpuSet current_affinity() {
    // The kernel may use more bits than glibc's fixed-size cpu_set_t.
    for(int count=CPU_SETSIZE;;count*=2) {
        CpuSet set(count);
        if(sched_getaffinity(0,set.bytes,set.bits.get())==0)return set;
        const int error=errno;
        if(error!=EINVAL || count>INT_MAX/2)throw std::system_error(error,std::generic_category());
    }
}
#else
using CoreTarget=uint64_t;
constexpr CoreTarget unpinned=0;
#endif

static std::vector<CoreTarget> physical_targets() {
    std::vector<CoreTarget> result;
#ifdef _WIN32
    if(GetActiveProcessorGroupCount()!=1)throw std::runtime_error("one processor group required");
    DWORD_PTR allowed=0,system=0;
    if(!GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system))
        throw std::system_error(GetLastError(),std::system_category());
    DWORD bytes=0;
    GetLogicalProcessorInformationEx(RelationProcessorCore,nullptr,&bytes);
    if(!bytes)throw std::system_error(GetLastError(),std::system_category());
    std::vector<unsigned char> buffer(bytes);
    if(!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),&bytes))
        throw std::system_error(GetLastError(),std::system_category());
    for(DWORD pos=0;pos<bytes;) {
        auto* record=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()+pos);
        if(record->Size<sizeof(DWORD)*2||record->Size>bytes-pos)
            throw std::runtime_error("invalid topology record");
        if(record->Relationship==RelationProcessorCore) {
            if(record->Processor.GroupCount!=1||record->Processor.GroupMask[0].Group!=0)
                throw std::runtime_error("nonzero processor group");
            uint64_t mask=(uint64_t)record->Processor.GroupMask[0].Mask&(uint64_t)allowed;
            if(mask)result.push_back(mask&(~mask+1));
        }
        pos+=record->Size;
    }
#elif defined(__linux__)
    const auto allowed=current_affinity();
    std::set<std::string> seen;
    for(int cpu=0;cpu<static_cast<int>(allowed.bytes*CHAR_BIT);++cpu) {
        if(!CPU_ISSET_S(cpu,allowed.bytes,allowed.bits.get()))continue;
        std::ifstream topology("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/topology/thread_siblings_list");
        std::string siblings;
        if(!std::getline(topology,siblings) || siblings.empty())
            throw std::runtime_error("cannot identify physical core for logical CPU "+std::to_string(cpu));
        if(seen.insert(siblings).second)result.push_back(cpu);
    }
#else
    throw std::runtime_error("physical core topology unavailable");
#endif
    if(result.empty())throw std::runtime_error("no physical cores allowed");
    return result;
}
struct AffinityScope {
#ifdef _WIN32
    DWORD_PTR previous=0;
    explicit AffinityScope(uint64_t mask) {
        if(mask) {
            previous=SetThreadAffinityMask(GetCurrentThread(),(DWORD_PTR)mask);
            if(!previous)throw std::system_error(GetLastError(),std::system_category());
        }
    }
    ~AffinityScope() { if(previous)SetThreadAffinityMask(GetCurrentThread(),previous); }
#elif defined(__linux__)
    std::unique_ptr<cpu_set_t,FreeCpuSet> previous;
    size_t bytes=0;
    explicit AffinityScope(CoreTarget cpu) {
        if(cpu==unpinned)return;
        auto allowed=current_affinity();
        if(cpu<0 || static_cast<size_t>(cpu)>=allowed.bytes*CHAR_BIT ||
           !CPU_ISSET_S(cpu,allowed.bytes,allowed.bits.get()))
            throw std::runtime_error("target CPU outside current affinity");
        CpuSet target(cpu+1);
        CPU_SET_S(cpu,target.bytes,target.bits.get());
        if(sched_setaffinity(0,target.bytes,target.bits.get())!=0)
            throw std::system_error(errno,std::generic_category());
        bytes=allowed.bytes;
        previous=std::move(allowed.bits);
    }
    ~AffinityScope() { if(previous)sched_setaffinity(0,bytes,previous.get()); }
#else
    explicit AffinityScope(uint64_t mask) { if(mask)throw std::runtime_error("pin unavailable"); }
#endif
};

class Team {
    int count_;Options options_;
    std::vector<std::thread> workers_;
    std::vector<CoreTarget> cores_;
    std::mutex wake_mutex_;
    std::condition_variable wake_,startup_;
    uint64_t generation_=0;
    int ready_=0,startup_error_=0;
    bool stop_=false;
    std::vector<float> x_,act_;
    std::vector<uint16_t> original_;
    Job job_;

    static void barrier(Counter& counter,int count) {
        counter.value.fetch_add(1,std::memory_order_release);
        unsigned spins=0;
        while(counter.value.load(std::memory_order_acquire)!=count) {
            _mm_pause();
            if(++spins==4096) { std::this_thread::yield();spins=0; }
        }
    }
    void rows(int id,bool gate) {
        Job& j=job_;
        auto compute=[&](int begin,int end) {
            if(gate) {
                for(int index=begin;index<end;index++) {
                    const int expert=index/j.middle,row=index%j.middle;
                    const float g=projection(j.matrices[expert][0],j.architecture==0?2*row:row,j.x);
                    const float u=projection(j.matrices[expert][1],j.architecture==0?2*row+1:row,j.x);
                    j.act[index]=activation(g,u,j.architecture,j.limit);
                }
            } else {
                for(int index=begin;index<end;index++) {
                    const int expert=index/j.hidden,row=index%j.hidden;
                    j.out[index]=to_bf16(projection(j.matrices[expert][2],row,
                        j.act+(size_t)expert*j.middle));
                }
            }
        };
        const int total=j.experts*(gate?j.middle:j.hidden);
        if(j.dynamic) {
            Counter& next=gate?j.gate_next:j.down_next;
            for(;;) {
                const int begin=next.value.fetch_add(j.chunk,std::memory_order_relaxed);
                if(begin>=total)break;
                compute(begin,std::min(begin+j.chunk,total));
            }
        } else {
            const int base=total/count_,extra=total%count_;
            const int begin=id*base+std::min(id,extra);
            compute(begin,begin+base+(id<extra));
        }
    }
    void participant(int id) noexcept {
        Job& j=job_;
        const unsigned previous_mxcsr=_mm_getcsr();
        _mm_setcsr(j.mxcsr);
        const auto gate_start=j.diagnostics?Clock::now():Clock::time_point{};
        try { rows(id,true); } catch(...) { j.error.store(3,std::memory_order_release); }
        if(j.diagnostics)j.timing[id].gate=ns(gate_start);
        barrier(j.gate_done,count_);
        const auto down_start=j.diagnostics?Clock::now():Clock::time_point{};
        if(!j.error.load(std::memory_order_acquire)) {
            try { rows(id,false); } catch(...) { j.error.store(3,std::memory_order_release); }
        }
        if(j.diagnostics)j.timing[id].down=ns(down_start);
        _mm_setcsr(previous_mxcsr);
        // No job/scratch access after publishing down_done. Master may reuse it.
        j.down_done.value.fetch_add(1,std::memory_order_release);
    }
    void worker(int id) noexcept {
        try {
            AffinityScope affinity(cores_.empty()?unpinned:cores_[id]);
            uint64_t seen=0;
            {
                std::lock_guard<std::mutex> lock(wake_mutex_);
                ++ready_;startup_.notify_one();
            }
            for(;;) {
                {
                    std::unique_lock<std::mutex> lock(wake_mutex_);
                    wake_.wait(lock,[&] { return stop_||generation_!=seen; });
                    if(stop_)return;
                    seen=generation_;
                }
                participant(id);
            }
        } catch(...) {
            // Only affinity/setup can throw outside participant(). Constructor
            // waits for every worker to report startup before publishing a job.
            std::lock_guard<std::mutex> lock(wake_mutex_);
            ++ready_;++startup_error_;startup_.notify_one();
        }
    }
public:
    Team(int count,const Options& options):count_(count),options_(options) {
        if(options.pin) {
            cores_=physical_targets();
            if((int)cores_.size()<count)throw std::runtime_error("insufficient physical cores");
        }
        job_.timing.resize(count);
        try {
            for(int id=1;id<count;id++)workers_.emplace_back([this,id] { worker(id); });
            std::unique_lock<std::mutex> lock(wake_mutex_);
            startup_.wait(lock,[&] { return ready_==count_-1; });
            if(startup_error_)throw std::runtime_error("worker affinity initialization failed");
        } catch(...) { close();throw; }
    }
    ~Team() { close(); }
    void close() noexcept {
        {
            std::lock_guard<std::mutex> lock(wake_mutex_);stop_=true;
        }
        wake_.notify_all();
        for(auto& worker:workers_)if(worker.joinable())worker.join();
        workers_.clear();
    }
    int threads()const { return count_; }
    void diagnostics(int enabled) { options_.diagnostics=enabled; }
    int run(const uint64_t* table,const uint16_t* input,uint16_t* output,
            int experts,int hidden,int middle,int bits,int architecture,float limit,uint64_t* stats) {
        AffinityScope affinity(cores_.empty()?unpinned:cores_[0]);
        const auto setup_start=options_.diagnostics?Clock::now():Clock::time_point{};
        x_.resize(hidden);act_.resize((size_t)experts*middle);original_.resize(hidden);
        std::memcpy(original_.data(),input,(size_t)hidden*sizeof(uint16_t));
        for(int col=0;col<hidden;col++)x_[col]=from_bf16(original_[col]);
        Job& j=job_;
        for(int expert=0;expert<experts;expert++)for(int part=0;part<3;part++) {
            const uint64_t* p=table+expert*9+part*3;
            if(!p[0]||!p[1])return 1;
            j.matrices[expert][part]={reinterpret_cast<const uint8_t*>(p[0]),
                reinterpret_cast<const void*>(p[1]),reinterpret_cast<const uint16_t*>(p[2]),
                part==2?hidden:(architecture==0?2*middle:middle),part==2?middle:hidden,bits};
        }
        j.x=x_.data();j.act=act_.data();j.out=output;
        j.experts=experts;j.hidden=hidden;j.middle=middle;j.limit=limit;j.threads=count_;j.architecture=architecture;
        j.dynamic=options_.dynamic!=0;j.chunk=options_.chunk;j.diagnostics=options_.diagnostics!=0;
        j.mxcsr=_mm_getcsr();
        j.gate_done.value.store(0,std::memory_order_relaxed);
        j.down_done.value.store(0,std::memory_order_relaxed);
        j.gate_next.value.store(0,std::memory_order_relaxed);
        j.down_next.value.store(0,std::memory_order_relaxed);
        j.error.store(0,std::memory_order_relaxed);
        if(j.diagnostics)stats[9]+=ns(setup_start);
        const auto phase_start=j.diagnostics?Clock::now():Clock::time_point{};
        {
            std::lock_guard<std::mutex> lock(wake_mutex_);++generation_;
        }
        wake_.notify_all();
        // Master participates and measures only its gate-barrier residual wait.
        const auto gate_start=j.diagnostics?Clock::now():Clock::time_point{};
        try { rows(0,true); } catch(...) { j.error.store(3,std::memory_order_release); }
        if(j.diagnostics)j.timing[0].gate=ns(gate_start);
        const auto gate_wait=j.diagnostics?Clock::now():Clock::time_point{};
        barrier(j.gate_done,count_);
        if(j.diagnostics) { stats[1]+=ns(phase_start);stats[7]+=ns(gate_wait); }
        const auto down_start=j.diagnostics?Clock::now():Clock::time_point{};
        if(!j.error.load(std::memory_order_acquire)) {
            try { rows(0,false); } catch(...) { j.error.store(3,std::memory_order_release); }
        }
        if(j.diagnostics)j.timing[0].down=ns(down_start);
        const auto down_wait=j.diagnostics?Clock::now():Clock::time_point{};
        barrier(j.down_done,count_);
        if(j.diagnostics) {
            stats[2]+=ns(down_start);stats[8]+=ns(down_wait);
            uint64_t max_gate=0,max_down=0;
            for(const auto& value:j.timing) {
                stats[3]+=value.gate;stats[4]+=value.down;
                max_gate=std::max(max_gate,value.gate);max_down=std::max(max_down,value.down);
            }
            stats[5]+=max_gate;stats[6]+=max_down;
        }
        ++stats[0];stats[10]=(uint64_t)count_;stats[11]=(uint64_t)options_.pin;
        stats[12]=(uint64_t)options_.dynamic;stats[13]=(uint64_t)options_.chunk;
        stats[14]=(uint64_t)x_.capacity()*sizeof(float)+(uint64_t)act_.capacity()*sizeof(float)
            +(uint64_t)original_.capacity()*sizeof(uint16_t);
        if(j.error.load(std::memory_order_acquire))return 3;
        // A compiler is free to choose NaN operand propagation when inlining the
        // unchanged projection at a new call site. Rerun every nonfinite output
        // through the original FFN to preserve payload/sign exactly. Input was
        // retained before any output store, including input/output alias cases.
        for(size_t index=0;index<(size_t)experts*hidden;index++) {
            if((output[index]&0x7f80u)==0x7f80u) {
                ++stats[15];
                return hf_cpu_ffn_reference(table,original_.data(),output,experts,hidden,middle,bits,architecture,limit,count_);
            }
        }
        return 0;
    }
};

// Intentionally process-lifetime bookkeeping: joining std::threads from a DLL
// static destructor under Windows loader lock can deadlock. Explicit close owns
// worker teardown. The library must remain loaded until close returns.
struct State { std::mutex mutex;Options options;std::unique_ptr<Team> team;uint64_t stats[16]{}; };
static State& state() { static State* value=new State;return *value; }
}

API int hf_cpu_team_configure(int enabled,int pin,int dynamic,int chunk) {
    if((enabled!=0&&enabled!=1)||(pin!=0&&pin!=1)||(dynamic!=0&&dynamic!=1)||chunk<1||chunk>1024)return 1;
    auto& s=team_candidate::state();std::unique_lock<std::mutex> lock(s.mutex,std::try_to_lock);
    if(!lock.owns_lock())return 4;
    s.team.reset();s.options.enabled=enabled;s.options.pin=pin;s.options.dynamic=dynamic;s.options.chunk=chunk;
    return 0;
}
API int hf_cpu_team_diagnostics(int enabled) {
    if(enabled!=0&&enabled!=1)return 1;
    auto& s=team_candidate::state();std::unique_lock<std::mutex> lock(s.mutex,std::try_to_lock);
    if(!lock.owns_lock())return 4;
    s.options.diagnostics=enabled;if(s.team)s.team->diagnostics(enabled);return 0;
}
API int hf_cpu_team_close() {
    auto& s=team_candidate::state();std::unique_lock<std::mutex> lock(s.mutex,std::try_to_lock);
    if(!lock.owns_lock())return 4;s.team.reset();return 0;
}
// stats: calls, gate-wall ns, down-wall ns, gate-work-sum ns, down-work-sum ns,
// gate-work-max-sum ns, down-work-max-sum ns, master-gate-wait ns,
// master-down-wait ns, setup ns, threads, pinned, dynamic, chunk, scratch bytes,
// original-reference-fallback calls. Phase timing is diagnostic, not additive
// decomposition: workers can start down while the master finishes gate barrier.
API int hf_cpu_team_stats(uint64_t* out,int count,int reset) {
    if(!out||count<16||(reset!=0&&reset!=1))return 1;
    auto& s=team_candidate::state();std::unique_lock<std::mutex> lock(s.mutex,std::try_to_lock);
    if(!lock.owns_lock())return 4;
    std::memcpy(out,s.stats,sizeof(s.stats));if(reset)std::memset(s.stats,0,sizeof(s.stats));return 0;
}
// Probe-only calling-thread FP environment helpers. Reserved MXCSR bits rejected.
API uint32_t hf_cpu_team_get_mxcsr() { return _mm_getcsr(); }
API int hf_cpu_team_set_mxcsr(uint32_t value) {
    if(value&0xffff0000u)return 1;_mm_setcsr(value);return 0;
}
API int hf_cpu_ffn(const uint64_t* table,const uint16_t* input,uint16_t* output,
        int experts,int hidden,int intermediate,int bits,int architecture,float limit,int threads) {
    if(!table||!input||!output||experts<1||experts>16||hidden<=0||intermediate<=0
            ||hidden%32||intermediate%32||(bits!=4&&bits!=8)||architecture<0||architecture>2
            ||threads<1||threads>256||!std::isfinite(limit)||limit<=0)return 1;
    try {
        auto& s=team_candidate::state();std::unique_lock<std::mutex> lock(s.mutex);
        if(!s.options.enabled) {
            ++s.stats[15];return hf_cpu_ffn_reference(table,input,output,experts,hidden,intermediate,
                bits,architecture,limit,threads);
        }
        if(!s.team||s.team->threads()!=threads)s.team.reset(new team_candidate::Team(threads,s.options));
        return s.team->run(table,input,output,experts,hidden,intermediate,bits,architecture,limit,s.stats);
    } catch(const std::bad_alloc&) { return 2; }
      catch(...) { return 3; }
}
