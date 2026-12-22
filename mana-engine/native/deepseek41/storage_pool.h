#pragma once
#include "storage_adaptive.h"
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <thread>
namespace mana_engine_storage {
// Background work cannot occupy the entire worker team. Demand tasks keep a
// worker and receive priority; already-issued OS reads finish normally.
struct pool {
    std::mutex mutex;std::condition_variable ready;
    std::deque<std::function<void()>> jobs,background;
    std::vector<std::thread> threads;
    bool stop=false,priority=false;int active_background=0;
    explicit pool(int n,bool prioritize=false):priority(prioritize){
        for(int i=0;i<n;++i)threads.emplace_back([this,n]{for(;;){
            std::function<void()> fn;bool bg=false;
            {std::unique_lock<std::mutex> lock(mutex);ready.wait(lock,[&]{return !jobs.empty()||(!background.empty()&&active_background<std::max(1,n-1))||(stop&&background.empty());});
             if(stop&&jobs.empty()&&background.empty())return;
             if(!jobs.empty()){fn=std::move(jobs.front());jobs.pop_front();}
             else{fn=std::move(background.front());background.pop_front();++active_background;bg=true;}}
            {task_scope scope(bg);fn();}
            if(bg){std::lock_guard<std::mutex>lock(mutex);--active_background;}ready.notify_all();
        }});
    }
    std::future<void> submit(std::function<void()> fn,bool prefetch=false){
        auto p=std::make_shared<std::packaged_task<void()>>(std::move(fn));auto result=p->get_future();
        {std::lock_guard<std::mutex>lock(mutex);if(stop)throw std::runtime_error("submit after I/O shutdown");
         (priority&&prefetch?background:jobs).emplace_back([p,prefetch]{task_scope scope(prefetch);(*p)();});}
        if(priority)ready.notify_all();else ready.notify_one();return result;
    }
    std::vector<std::future<void>> submit_batch(std::vector<std::function<void()>> work){
        std::vector<std::function<void()>> pending;pending.reserve(work.size());
        std::vector<std::future<void>> result;result.reserve(work.size());
        for(auto&fn:work){auto p=std::make_shared<std::packaged_task<void()>>(std::move(fn));
            result.emplace_back(p->get_future());pending.emplace_back([p]{(*p)();});}
        size_t queued=0;
        {std::unique_lock<std::mutex>lock(mutex);
         try{for(auto&fn:pending){jobs.emplace_back(std::move(fn));++queued;}}
         catch(...){lock.unlock();ready.notify_all();for(size_t i=0;i<queued;++i)result[i].wait();throw;}}
        ready.notify_all();return result;
    }
    ~pool(){{std::lock_guard<std::mutex>lock(mutex);stop=true;}ready.notify_all();for(auto&t:threads)t.join();}
};
}
