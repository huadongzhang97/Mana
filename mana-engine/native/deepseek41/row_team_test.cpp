#include "row_team.h"
#include <stdexcept>
#include <vector>
#include <cstdio>
int main(){
    try{
        for(int threads:{1,2,7,16}){
            mana_engine41::row_team team(threads);
            std::vector<int> x(threads),y(threads);
            for(int epoch=1;epoch<=500;++epoch){
                team.run([&](int i,int n,int phase){
                    if(phase==0)x[i]=epoch+i;
                    if(phase==1){int sum=0;for(int a:x)sum+=a;y[i]=sum;}
                    if(phase==2&&y[i]!=n*epoch+n*(n-1)/2)throw std::runtime_error("phase visibility failure");
                },3);
            }
            for(int failing=0;failing<3;++failing){
                bool caught=false;
                try{team.run([&](int i,int,int phase){if(i==0&&phase==failing)throw std::runtime_error("injected");},3);}
                catch(const std::runtime_error&){caught=true;}
                if(!caught)throw std::runtime_error("worker exception lost");
                team.run([](int,int,int){},3);
            }
        }
        puts("2000 dependent phase jobs, all worker failure phases and recovery passed");
        return 0;
    }catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
}
