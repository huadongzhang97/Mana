// Independent llama.cpp reference: tokenizer parity or CPU model logits/generation.
#include "llama.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>
#include <algorithm>
#include <string>

int main(int argc, char ** argv) {
    if(argc<5) { std::cerr<<"model.gguf prompt.txt output-prefix tokens (0 = vocab only)\n";return 2; }
    int count=std::stoi(argv[4]);
    std::ifstream input(argv[2],std::ios::binary);
    if(!input) return 3;
    std::string prompt((std::istreambuf_iterator<char>(input)),{});
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.vocab_only=count==0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 4;
    auto vocab=llama_model_get_vocab(model);
    std::vector<llama_token> ids(prompt.size()+32);
    int n=llama_tokenize(vocab,prompt.data(),(int)prompt.size(),ids.data(),(int)ids.size(),false,true);
    if(n<0) { ids.resize(-n);n=llama_tokenize(vocab,prompt.data(),(int)prompt.size(),ids.data(),(int)ids.size(),false,true); }
    if(n<=0) return 5;
    ids.resize(n);
    std::ofstream tokens(std::string(argv[3])+".tokens.txt");
    for(auto id:ids) tokens<<id<<" ";
    tokens<<"\n";tokens.flush();
    if(count>0) {
        auto cp=llama_context_default_params();
        cp.n_ctx=1024;cp.n_batch=512;cp.n_ubatch=512;cp.n_threads=16;cp.n_threads_batch=16;
        auto ctx=llama_init_from_model(model,cp);
        if(!ctx) return 6;
        auto batch=llama_batch_get_one(ids.data(),n);
        if(llama_decode(ctx,batch)) return 7;
        int size=llama_vocab_n_tokens(vocab);
        auto logits=llama_get_logits_ith(ctx,-1);
        std::ofstream output(std::string(argv[3])+".logits.f32",std::ios::binary);
        output.write((const char*)logits,size*sizeof(float));output.close();
        for(int i=0;i<count;++i) {
            logits=llama_get_logits_ith(ctx,-1);
            llama_token id=(llama_token)(std::max_element(logits,logits+size)-logits);
            tokens<<id<<" ";tokens.flush();
            if(llama_vocab_is_eog(vocab,id)) break;
            if(i+1<count && llama_decode(ctx,llama_batch_get_one(&id,1))) return 8;
        }
        tokens<<"\n";
        llama_free(ctx);
    }
    llama_model_free(model);llama_backend_free();
    return 0;
}
