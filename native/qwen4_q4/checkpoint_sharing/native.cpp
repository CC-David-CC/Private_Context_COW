// CPU-only PCC snapshot loader and GGUF matrix kernels. No llama server or CUDA.
#include "strata/core/conversation_file.hpp"
#include <ggml-cpu.h>
#include <ggml.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
using namespace strata::core;
namespace {
SavedConversation image;
SessionFileIdentity origin;
}

extern "C" int load_state(const char* file, uint64_t model, uint64_t config) {
    image=SavedConversation{};
    origin={};
    if(model!=0x377e59cebcf39b2eULL ||
       (config!=0x584ad5d63dc9a792ULL && config!=0x050b29f96d816f9fULL &&
        config!=0x4568e90341297e9bULL)) return -3;
    SessionReadLimits limits;
    limits.max_file_bytes = 6144ULL << 20;
    limits.max_tokens = 321024;
    limits.max_checkpoints = 4;
    limits.max_kv_layers = 15;
    size_t bytes;
    std::string error;
    if (!session_file_read(file, {model, config}, image, bytes, error, limits)) {
        std::cerr << error << "\n";
        return -1;
    }
    if (image.loop_key != 0xbe1483ee32dcf101ULL || image.live.ids.empty() || !image.live.imgs.empty() ||
        image.layer_lo != 0 || image.layer_hi != 40 || image.kv.size() != 15 ||
        image.live.gdn.size() != 92209152 || image.live.ple.size()!=294912) return -2;
    origin={model,config};
    return image.live.ids.size();
}
extern "C" int64_t state_array(int i,int part,void* dst,int64_t capacity) {
    if (i<0) {
        auto &l=image.live;
        if (part==0) {
            int64_t size=l.ids.size()*4;
            if (dst && capacity==size) std::memcpy(dst,l.ids.data(),size);
            return size;
        }
        const auto &v=part==1?l.gdn:part==2?l.ple:part==3?l.tails:part==4?l.dead:l.block_pos;
        if (dst && capacity==int64_t(v.size())) std::memcpy(dst,v.data(),v.size());
        return v.size();
    }
    if (i >= int(image.kv.size())) return -1;
    const auto &kv=image.kv[i];
    if (part<0) {
        int64_t shape[]={kv.format,kv.cells,kv.heads,kv.head_dim,kv.page_size,kv.pooled_rows,kv.idx_dim};
        if (dst && capacity==sizeof(shape)) std::memcpy(dst,shape,sizeof(shape));
        return sizeof(shape);
    }
    const auto &v=part==0?kv.k:part==1?kv.v:part==2?kv.k_scale:part==3?kv.v_scale:kv.pooled;
    if (dst && capacity==int64_t(v.size()) && !v.read(dst,0,v.size())) return -1;
    return v.size();
}
extern "C" void init_cpu() { ggml_cpu_init(); }
extern "C" void free_state() {image=SavedConversation{};}
extern "C" int embedding(int dtype,const void* row,float* output,int n) {
    auto traits=ggml_get_type_traits(ggml_type(dtype));
    if (!traits || !traits->to_float) return -1;
    traits->to_float(row,output,n);
    return 0;
}
extern "C" int product(int dtype,int cols,int rows,const void* weights,const float* input,float* output) {
    auto traits=ggml_get_type_traits_cpu(ggml_type(dtype));
    if (!traits || !traits->vec_dot) return -1;
    size_t stride=ggml_row_size(ggml_type(dtype),cols);
    size_t bytes=ggml_row_size(traits->vec_dot_type,cols);
    thread_local std::vector<float> temp;
    const auto* convert=ggml_get_type_traits_cpu(traits->vec_dot_type);
    const void *x=input;
    if (traits->vec_dot_type!=GGML_TYPE_F32) {
        if (!convert || !convert->from_float) return -2;
        temp.resize((bytes+3)/4);
        convert->from_float(input,temp.data(),cols);
        x=temp.data();
    }
    #pragma omp parallel for schedule(static) if(rows>=128)
    for(int i=0;i<rows;i++)
        traits->vec_dot(cols,output+i,0,(const char*)weights+i*stride,0,x,0,1);
    return 0;
}

// Only extend a trusted synthetic two-pass image, preserving committed prefix bytes.
extern "C" int extend_state(const char *dest, int n, const int32_t *ids,
                            const float *gdn, const float *ple, const float *tails,
                            const int8_t *quant, const uint16_t *scale, const float *pools) {
    auto &l = image.live;
    int start = l.ids.size(), count = n - start;
    if (start < 4 || n > 321024 || count < 1 || count > 1024 ||
        image.kv.size() != 15 || image.loop_key != 0xbe1483ee32dcf101ULL ||
        l.tails.size()!=21504 || l.dead.size()!=7168 || l.block_pos.size()!=56 ||
        !std::equal(l.ids.begin(), l.ids.end(), ids)) return -1;
    l.ids.assign(ids,ids+n);
    std::memcpy(l.gdn.data(),gdn,l.gdn.size());
    std::memcpy(l.ple.data(),ple,l.ple.size());
    std::memcpy(l.tails.data(),tails,l.tails.size());
    auto put=[](ConversationBuffer &buf, size_t offset, const void *src, size_t length){
        return buf.visit(offset,length,[&](uint8_t *p,size_t len,size_t at){
            std::memcpy(p,static_cast<const uint8_t*>(src)+at-offset,len);
            return true;
        });
    };
    for(int i=0;i<15;++i) {
        auto &kv=image.kv[i];
        if(kv.heads!=2 || kv.head_dim!=256 || kv.page_size!=4 || kv.format!=1 ||
           kv.cells!=(start+3)/4*4 || kv.pooled_rows!=(i<14?start/4+1:0)) return -2;
        kv.cells=(n+3)/4*4;
        for(int part=0;part<2;++part) {
            auto &v=part?kv.v:kv.k;
            auto &s=part?kv.v_scale:kv.k_scale;
            v.resize(kv.cells*512);
            s.resize(kv.cells*16);
            for(int t=start;t<n;++t) for(int head=0;head<2;++head){
                size_t at=(t/4*2+head)*4+t%4;
                size_t src=(((i*2+part)*count+t-start)*2+head);
                if(!put(v,at*256,quant+src*256,256) || !put(s,at*8,scale+src*4,8)) return -3;
            }
        }
        if(i==14) continue;
        int32_t pos=(n/4-1)*4;
        std::memcpy(l.block_pos.data()+i*4,&pos,4);
        kv.pooled_rows=n/4+1;
        kv.pooled.resize(kv.pooled_rows*512);
        int rows=n/4-start/4;
        if(rows && !put(kv.pooled,start/4*512,pools+i*rows*128,rows*512)) return -4;
        if(!put(kv.pooled,n/4*512,l.dead.data()+i*512,512)) return -5;
    }
    size_t bytes=0;
    std::string error;
    if(!session_file_write(dest,image,origin,bytes,error)){
        std::cerr<<error<<"\n";
        return -6;
    }
    return 0;
}
