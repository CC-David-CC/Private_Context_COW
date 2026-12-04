// PCC native ordinary-backprop training. No Python tensor/autograd runtime.
// The differentiable graph is explicit: unsupported gradient paths fail closed.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include "hash/sha256/sha256.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <fcntl.h>
#include <sys/stat.h>
#include <execinfo.h>
#include <dlfcn.h>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
using json=nlohmann::json;
static void need(bool ok,const std::string &why){if(!ok)throw std::runtime_error(why);}
using T=ggml_tensor;
static ggml_backend_t(*cuda_init)(int)=nullptr;
static void load_cuda(){
    if(cuda_init)return;
    need(std::strlen(PCC_CUDA_BACKEND)>0,"This CPU-only build cannot execute CUDA requests");
    // The inspected FP32 profile bypasses inference MMF/TF32 operand rounding.
    // Its actual binary is fingerprinted by build.py and qualified by VJPs.
    setenv("GGML_CUDA_F32_ACTIVATIONS","1",1);
    setenv("NVIDIA_TF32_OVERRIDE","0",1);
    // The pinned engine builds CUDA as a directly linked backend rather than
    // a GGML_BACKEND_DL plugin. Use its exported native initializer explicitly.
    auto*library=dlopen(PCC_CUDA_BACKEND,RTLD_NOW|RTLD_GLOBAL);need(library,"Cannot open pinned native CUDA backend");
    cuda_init=reinterpret_cast<ggml_backend_t(*)(int)>(dlsym(library,"ggml_backend_cuda_init"));
    need(cuda_init,"Pinned backend does not export native CUDA initialization");
}
static std::vector<float> read_tensor(T *t){
    need(t&&t->type==GGML_TYPE_F32,"Expected F32 tensor");
    need(t->buffer||(t->view_src&&t->view_src->buffer),"Unallocated result "+std::string(t->name)+" op="+ggml_op_name(t->op));
    std::vector<float> v(ggml_nelements(t));ggml_backend_tensor_get(t,v.data(),0,v.size()*4);return v;
}
static void put(T*t,const std::vector<float>&v){need(size_t(ggml_nelements(t))==v.size(),"Tensor size mismatch");ggml_backend_tensor_set(t,v.data(),0,v.size()*4);}
struct Context {
    ggml_context *p;
    explicit Context(size_t bytes):p(ggml_init({bytes,nullptr,true})){need(p,"Metadata allocation failed");}
    ~Context(){ggml_free(p);}
    Context(const Context&)=delete;Context&operator=(const Context&)=delete;
};
struct Device {
    ggml_backend_t backend=nullptr;
    std::string name;
    bool allocation_guard=false;
    size_t fixed_bytes=0,scratch_bytes=0,reserve_bytes=0,budget_bytes=0,host_reserve_bytes=0;
    size_t peak_planned_graph=0,checked_graphs=0;
    static size_t host_available(){
        std::ifstream in("/proc/meminfo");std::string line;
        while(std::getline(in,line))if(line.rfind("MemAvailable:",0)==0)return std::stoull(line.substr(13))*1024;
        throw std::runtime_error("Cannot establish current host memory");
    }
    static size_t room(size_t total,size_t charged){return total>charged?total-charged:0;}
    size_t graph_limit(){
        size_t free=0,total=0;ggml_backend_dev_memory(ggml_backend_get_device(backend),&free,&total);
        if(name=="CPU")free=host_available();
        return std::min(room(free,scratch_bytes+reserve_bytes),room(budget_bytes,fixed_bytes+scratch_bytes+reserve_bytes));
    }
    void observed_graph(size_t bytes,size_t limit){
        ++checked_graphs;peak_planned_graph=std::max(peak_planned_graph,bytes);
        std::cerr<<"GRAPH_ALLOCATION_PLAN "<<json({{"device",name},{"buffer_bytes",bytes},{"limit_bytes",limit},{"admitted",bytes<=limit}}).dump()<<std::endl;
    }
    explicit Device(const std::string &n):name(n){
        if(n=="CPU")backend=ggml_backend_cpu_init();
        else if(n.rfind("CUDA",0)==0){load_cuda();auto id=n.substr(4);need(!id.empty()&&std::all_of(id.begin(),id.end(),::isdigit)&&id==std::to_string(std::stoi(id)),"Canonical explicit CUDA device index required");backend=cuda_init(std::stoi(id));}
        else throw std::runtime_error("Unsupported training backend "+n);
        need(backend,"Missing native backend "+n);
        if(n=="CPU")ggml_backend_cpu_set_n_threads(backend,8);
    }
    ~Device(){ggml_backend_free(backend);}
};
struct Parameter {T*w=nullptr,*grad=nullptr,*a=nullptr,*b=nullptr,*da=nullptr,*db=nullptr;};
struct Block {
    Device &device;Context ctx{8*1024*1024};
    std::map<std::string,Parameter> params;
    ggml_backend_buffer_t buffer=nullptr;
    bool full;int rank;
    Block(Device&d,bool f,int r):device(d),full(f),rank(r){}
    ~Block(){ggml_backend_buffer_free(buffer);}
    T *create(const std::string &name,int64_t n0,int64_t n1=1){
        auto*t=ggml_new_tensor_2d(ctx.p,GGML_TYPE_F32,n0,n1);ggml_set_name(t,name.c_str());return t;
    }
    void add_adapter(const std::string& name,int64_t n0,int64_t n1){
        auto& p=params[name];
        p.a=create(name+".lora_a",n0,rank);p.b=create(name+".lora_b",rank,n1);
        ggml_set_param(p.a);ggml_set_param(p.b);
        p.da=create(name+".lora_a.gradient",n0,rank);p.db=create(name+".lora_b.gradient",rank,n1);
    }
    void add(const std::string &name,int64_t n0,int64_t n1,bool linear){
        auto&p=params[name];p.w=create(name,n0,n1);
        if(full){ggml_set_param(p.w);p.grad=create(name+".gradient",n0,n1);}
        else if(linear)add_adapter(name,n0,n1);
    }
    void allocate(){
        buffer=ggml_backend_alloc_ctx_tensors(ctx.p,device.backend);need(buffer,"Parameter allocation failed on "+device.name);
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    std::vector<std::pair<T*,T*>> trainable(){
        std::vector<std::pair<T*,T*>> out;
        for(auto &[n,p]:params){if(p.grad)out.push_back({p.w,p.grad});if(p.a){out.push_back({p.a,p.da});out.push_back({p.b,p.db});}}
        return out;
    }
    void zero(){for(auto[p,g]:trainable())ggml_backend_tensor_memset(g,0,0,ggml_nbytes(g));}
    void initialize_adapters(){
        std::mt19937 rng(20261023);std::normal_distribution<float>normal(0,.01f);
        for(auto &[n,p]:params)if(p.a){std::vector<float>a(ggml_nelements(p.a));for(auto&v:a)v=normal(rng);put(p.a,a);put(p.b,std::vector<float>(ggml_nelements(p.b),0));}
        zero();
    }
};
struct Graph {
    // Mixed 32-token recurrent examples can exceed 65,536 nodes after backward
    // expansion. This bounds graph bookkeeping; tensor operations are unchanged.
    static constexpr size_t default_capacity=262144;
    size_t capacity;bool efficient_sequence;
    Device &device;Context ctx;ggml_cgraph*g;
    static size_t bounded_capacity(size_t tokens,size_t layers,bool llama_dense=false,bool dense_action=false){
        if(dense_action){
            need(llama_dense&&tokens>=2&&tokens<=8192&&layers>=1&&layers<=42,"Bounded dense-action graph limits exceeded");
            // Ordinary-Llama attention/MLP operators batch the token dimension;
            // they do not unroll one operator chain per token as the recurrent
            // path does. Keep the existing hard node arena, with <=256 selected
            // loss columns. Tensor-buffer admission remains per actual graph.
            return default_capacity;
        }
        need((tokens<=32768&&layers<=2)||(tokens<=512&&layers<=size_t(llama_dense?42:32)),"Bounded sequence graph limits exceeded");
        size_t wanted=tokens*layers*256+65536,result=default_capacity;
        while(result<wanted)result*=2;
        return result;
    }
    static size_t metadata_bytes(size_t nodes){
        if(nodes==default_capacity)return 128*1024*1024;
        return ggml_graph_overhead_custom(nodes,true)+2*nodes*ggml_tensor_overhead()+16*1024*1024;
    }
    std::vector<Device*> devices;
    std::map<T*,Device*> placements;
    std::unique_ptr<Device>scheduler_cpu;
    ggml_backend_sched_t sched=nullptr;
    ggml_gallocr_t direct_allocator=nullptr;
    std::vector<std::pair<T*,std::vector<float>>> data;
    std::vector<std::pair<T*,std::vector<int32_t>>> ids;
    std::map<int,T*> causal_masks;
    bool recompute_attention=false;
    std::vector<T*> attention_probabilities;
    std::vector<T*> preserved_loss_seeds;
    explicit Graph(Device&d):Graph(std::vector<Device*>{&d}){}
    explicit Graph(const std::vector<Device*>&ds,size_t nodes=default_capacity,bool efficient=false):
        capacity(nodes),efficient_sequence(efficient),device(*ds.at(0)),ctx(metadata_bytes(nodes)),devices(ds){
        g=ggml_new_graph_custom(ctx.p,capacity,true);
    }
    ~Graph(){ggml_backend_sched_free(sched);ggml_gallocr_free(direct_allocator);}
    T*input(int64_t n0,int64_t n1,const std::vector<float>&v){
        auto*t=ggml_new_tensor_2d(ctx.p,GGML_TYPE_F32,n0,n1);ggml_set_input(t);data.push_back({t,v});return t;
    }
    T*zeros(int64_t a,int64_t b=1,int64_t c=1){
        auto*t=ggml_new_tensor_3d(ctx.p,GGML_TYPE_F32,a,b,c);ggml_set_input(t);data.push_back({t,std::vector<float>(a*b*c,0)});return t;
    }
    T*constant(float v){return input(1,1,{v});}
    T*indices(const std::vector<int32_t>&v){auto*t=ggml_new_tensor_1d(ctx.p,GGML_TYPE_I32,v.size());ggml_set_input(t);ids.push_back({t,v});return t;}
    T*shared_causal_mask(int n){
        auto found=causal_masks.find(n);if(found!=causal_masks.end())return found->second;
        std::vector<float>values(size_t(n)*n,0);
        for(int query=0;query<n;++query)for(int key=query+1;key<n;++key)values[size_t(query)*n+key]=-INFINITY;
        auto*t=input(n,n,values);causal_masks.emplace(n,t);return t;
    }
    T*sigmoid(T*x){auto*one=ggml_repeat(ctx.p,constant(1),x);return ggml_div(ctx.p,one,ggml_add(ctx.p,one,ggml_exp(ctx.p,ggml_neg(ctx.p,x))));}
    T*norm(T*x,T*w,float eps){return ggml_mul(ctx.p,ggml_rms_norm(ctx.p,x,eps),w);}
    T*linear(Block&block,const std::string&name,T*x){
        auto it=block.params.find(name);need(it!=block.params.end(),"Missing weight "+name);auto&p=it->second;
        auto*y=ggml_mul_mat(ctx.p,p.w,x);ggml_mul_mat_set_prec(y,GGML_PREC_F32);
        if(p.a){auto*z=ggml_mul_mat(ctx.p,p.a,x);ggml_mul_mat_set_prec(z,GGML_PREC_F32);z=ggml_mul_mat(ctx.p,p.b,z);ggml_mul_mat_set_prec(z,GGML_PREC_F32);y=ggml_add(ctx.p,y,z);}
        return y;
    }
    void forward(T*out){ggml_set_output(out);ggml_build_forward_expand(g,out);}
    void stage(T*out,Device&where){
        const int begin=ggml_graph_n_nodes(g);forward(out);
        for(int i=begin;i<ggml_graph_n_nodes(g);++i)placements.emplace(ggml_graph_node(g,i),&where);
    }
    void backward(T*loss,Block &block){
        ggml_set_loss(loss);forward(loss);
        const int n=ggml_graph_n_nodes(g);std::vector<T*>acc(n,nullptr);
        auto params=block.trainable();
        for(int i=0;i<n;++i)for(auto[w,dw]:params)if(ggml_graph_node(g,i)==w)acc[i]=dw;
        ggml_build_backward_expand(ctx.p,g,acc.data());
        for(auto[w,dw]:params)need(ggml_graph_get_grad(g,w),"Missing gradient for "+std::string(w->name));
    }
    void backward(T*loss,const std::vector<std::unique_ptr<Block>>&blocks){
        ggml_set_loss(loss);forward(loss);
        const int n=ggml_graph_n_nodes(g);std::vector<T*>acc(n,nullptr);std::vector<std::pair<T*,T*>>params;
        for(auto&block:blocks){auto ps=block->trainable();params.insert(params.end(),ps.begin(),ps.end());}
        for(int i=0;i<n;++i)for(auto[w,dw]:params)if(ggml_graph_node(g,i)==w)acc[i]=dw;
        // One reverse pass through the complete graph. No section boundary
        // receives an externally manufactured adjoint in this standard path.
        ggml_build_backward_expand(ctx.p,g,acc.data());
        for(int i=0;i<n;++i){auto*t=ggml_graph_node(g,i);auto*d=ggml_graph_get_grad(g,t);auto it=placements.find(t);if(d&&it!=placements.end())placements.emplace(d,it->second);}
        for(auto[w,dw]:params)need(ggml_graph_get_grad(g,w),"Missing full-graph gradient for "+std::string(w->name));
        if(recompute_attention)rematerialize_attention(n);
    }
    void rematerialize_attention(int forward_nodes){
        // First build the ordinary complete reverse graph. Replace only its
        // reads of saved attention probabilities by equal recomputed values;
        // no loss/parameter derivative or external section adjoint is supplied.
        std::vector<T*>original;
        for(int i=0;i<ggml_graph_n_nodes(g);++i)original.push_back(ggml_graph_node(g,i));
        // The old graph owns the reverse-mode loss->loss accumulator map.
        // Preserve its actual seed tensors before rebuilding topology; the
        // new forward-expansion metadata has no autodiff accumulator map.
        for(int i=0;i<forward_nodes;++i)if(original[i]->flags&GGML_TENSOR_FLAG_LOSS){
            auto*seed=ggml_graph_get_grad_acc(g,original[i]);need(seed,"Attention recomputation lost the original loss gradient seed");
            preserved_loss_seeds.push_back(seed);
        }
        std::map<T*,T*>replacement;
        for(auto*probability:attention_probabilities){
            need(probability->op==GGML_OP_SOFT_MAX&&probability->src[0]->op==GGML_OP_MUL_MAT,"Attention recomputation requires its inspected scaled masked softmax");
            auto*score=probability->src[0];
            auto*again=ggml_mul_mat(ctx.p,score->src[0],score->src[1]);ggml_mul_mat_set_prec(again,GGML_PREC_F32);
            float scale=1,max_bias=0;std::memcpy(&scale,probability->op_params,sizeof(float));std::memcpy(&max_bias,(char*)probability->op_params+sizeof(float),sizeof(float));
            auto*value=ggml_soft_max_ext(ctx.p,again,probability->src[1],scale,max_bias);
            replacement.emplace(probability,value);
            auto where=placements.find(probability);need(where!=placements.end(),"Attention recomputation lost original device ownership");
            placements.emplace(again,where->second);placements.emplace(value,where->second);
        }
        size_t rewritten=0;
        for(size_t i=size_t(forward_nodes);i<original.size();++i){
            auto*t=original[i];
            for(auto&source:t->src){auto found=replacement.find(source);if(found!=replacement.end()){source=found->second;++rewritten;}}
            auto view=replacement.find(t->view_src);if(view!=replacement.end())t->view_src=view->second;
        }
        need(!replacement.empty()&&rewritten>=replacement.size(),"Attention recomputation has no backward consumers");
        // Rebuild topology from every original node, preserving accumulator
        // side effects and output flags. Direct expansion deliberately does
        // not mark every intermediate tensor as an output/lifetime root.
        auto*rebuilt=ggml_new_graph_custom(ctx.p,capacity,true);
        for(auto*t:original)ggml_build_forward_expand(rebuilt,t);
        g=rebuilt;
        std::cerr<<"ATTENTION_RECOMPUTE "<<json({{"attention_tensors",replacement.size()},{"backward_reads_rewritten",rewritten},{"nodes",ggml_graph_n_nodes(g)}}).dump()<<std::endl;
    }
    void compute(){
        // No silent CPU fallback for a selected GPU training graph.
        for(int i=0;i<ggml_graph_n_nodes(g);++i){auto*t=ggml_graph_node(g,i);bool supported=false;for(auto*d:devices)supported|=ggml_backend_supports_op(d->backend,t);need(supported,"Unsupported native gradient op "+std::string(ggml_op_name(t->op)));}
        const bool direct_backend=efficient_sequence&&devices.size()==1;
        if(direct_backend){
            // A single selected backend has no cross-device splits. The generic scheduler
            // reserves metadata for every possible split; avoid that irrelevant
            // upper bound while executing the identical complete graph.
            direct_allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(device.backend));
            need(direct_allocator,"Single-backend allocator construction failed");
            if(device.allocation_guard){
                size_t bytes=0;ggml_gallocr_reserve_n_size(direct_allocator,g,nullptr,nullptr,&bytes);
                const size_t limit=device.graph_limit();device.observed_graph(bytes,limit);
                need(bytes<=limit,"Graph allocation admission refused on "+device.name);
                need(ggml_gallocr_reserve(direct_allocator,g),"Admitted graph buffer allocation failed");
            }
            need(ggml_gallocr_alloc_graph(direct_allocator,g),"Single-backend graph allocation failed");
            std::cerr<<"DIRECT_GRAPH_ALLOCATION bytes="<<ggml_gallocr_get_buffer_size(direct_allocator,0)<<std::endl;
        }else{
        std::vector<ggml_backend_t>backends;for(auto*d:devices)backends.push_back(d->backend);
        // GGML requires a final CPU backend for scheduler administration. Every
        // actual tensor op is explicitly placed on an admitted device below;
        // this is not permission to offload an unsupported gradient to the CPU.
        if(devices.back()->name!="CPU"){scheduler_cpu=std::make_unique<Device>("CPU");backends.push_back(scheduler_cpu->backend);}
        // The built graph is final. Count its actual nodes and leaves instead
        // of reserving scheduler splits for every unused bookkeeping slot.
        size_t scheduler_nodes=capacity;
        if(efficient_sequence){
            // The pinned public API exposes nodes but no leaf-count accessor.
            // Walk their actual source/view tensors to include every live leaf.
            std::set<T*>live;std::vector<T*>pending;
            for(int i=0;i<ggml_graph_n_nodes(g);++i)pending.push_back(ggml_graph_node(g,i));
            while(!pending.empty()){
                auto*t=pending.back();pending.pop_back();if(!live.insert(t).second)continue;
                for(int s=0;s<GGML_MAX_SRC;++s)if(t->src[s])pending.push_back(t->src[s]);
                if(t->view_src)pending.push_back(t->view_src);
            }
            scheduler_nodes=live.size()+16;
        }
        sched=ggml_backend_sched_new(backends.data(),nullptr,backends.size(),scheduler_nodes,false,false);
        for(int i=0;i<ggml_graph_n_nodes(g);++i){
            auto*t=ggml_graph_node(g,i);Device*owner=nullptr;auto existing=placements.find(t);
            if(existing!=placements.end())owner=existing->second;
            if(!owner&&t->buffer){auto*dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));for(auto*d:devices)if(ggml_backend_get_device(d->backend)==dev)owner=d;}
            for(int s=0;!owner&&s<GGML_MAX_SRC;++s)if(t->src[s]){
                auto it=placements.find(t->src[s]);if(it!=placements.end())owner=it->second;
                if(!owner&&t->src[s]->buffer){auto*dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->src[s]->buffer));for(auto*d:devices)if(ggml_backend_get_device(d->backend)==dev)owner=d;}
            }
            if(!owner)owner=&device;
            need(ggml_backend_supports_op(owner->backend,t),"Assigned GPU cannot execute "+std::string(ggml_op_name(t->op)));
            placements[t]=owner;ggml_backend_sched_set_tensor_backend(sched,t,owner->backend);
        }
        need(sched,"Scheduler construction failed");
        if(device.allocation_guard){
            std::vector<size_t>limits(backends.size()),sizes(backends.size());
            for(size_t i=0;i<devices.size();++i)limits[i]=devices[i]->graph_limit();
            if(backends.size()>devices.size())limits.back()=Device::room(Device::host_available(),device.host_reserve_bytes);
            const bool allocated=ggml_backend_sched_alloc_graph_bounded(sched,g,limits.data(),sizes.data());
            bool admitted=true;
            for(size_t i=0;i<devices.size();++i){devices[i]->observed_graph(sizes[i],limits[i]);admitted=admitted&&sizes[i]<=limits[i];}
            if(backends.size()>devices.size()){
                admitted=admitted&&sizes.back()<=limits.back();
                std::cerr<<"GRAPH_HOST_TRANSFER_PLAN "<<json({{"buffer_bytes",sizes.back()},{"limit_bytes",limits.back()}}).dump()<<std::endl;
            }
            need(admitted,"Graph allocation admission refused on assigned backends");
            need(allocated,"Bounded graph allocation failed on "+device.name);
        }else need(ggml_backend_sched_alloc_graph(sched,g),"Graph allocation failed on "+device.name);
        for(int i=0;i<ggml_graph_n_nodes(g);++i){auto*t=ggml_graph_node(g,i);if(t->op!=GGML_OP_NONE&&device.name!="CPU")need(ggml_backend_sched_get_tensor_backend(sched,t)!=scheduler_cpu->backend,"Unexpected CPU compute in GPU training graph");}
        }
        for(auto &[t,v]:data){need(t->buffer,"Unallocated/unused floating graph input");put(t,v);}
        for(auto &[t,v]:ids){need(t->buffer,"Unallocated/unused integer graph input");ggml_backend_tensor_set(t,v.data(),0,v.size()*4);}
        for(int i=0;i<ggml_graph_n_nodes(g);++i){auto*t=ggml_graph_node(g,i);if(t->flags&GGML_TENSOR_FLAG_LOSS){auto*d=ggml_graph_get_grad_acc(g,t);if(d){float one=1;ggml_backend_tensor_set(d,&one,0,4);}}}
        for(auto*seed:preserved_loss_seeds){need(seed->buffer,"Unallocated preserved loss gradient seed");float one=1;ggml_backend_tensor_set(seed,&one,0,4);}
        need((direct_backend?ggml_backend_graph_compute(device.backend,g):ggml_backend_sched_graph_compute(sched,g))==GGML_STATUS_SUCCESS,"Native graph execution failed");
        for(auto*d:devices)ggml_backend_synchronize(d->backend);
    }
};
struct Geometry {
    int hidden=4,ffn=8,vocab=7,layers=2,heads=2,kvheads=1,head=2;
    int state=2,kheads=1,vheads=2,kernel=3,interval=2,rotary=2,rope_type=0;
    int context=32768;float eps=1e-6f,freq=10000;bool llama_dense=false;
    int sections[4]={0,0,0,0};
};
static T*column(Graph&g,T*x,int t){return ggml_view_1d(g.ctx.p,x,x->ne[0],size_t(t)*x->nb[1]);}
static T*place(Graph&g,T*dst,T*src,int t){return ggml_set(g.ctx.p,dst,src,dst->nb[1],dst->nb[2],dst->nb[3],size_t(t)*dst->nb[1]);}
static T*join_columns(Graph&g,std::vector<T*> columns,int rows){
    need(!columns.empty(),"Empty sequence assembly");
    for(auto &column:columns)column=ggml_reshape_2d(g.ctx.p,column,rows,1);
    while(columns.size()>1){
        std::vector<T*>next;next.reserve((columns.size()+1)/2);
        for(size_t i=0;i<columns.size();i+=2)next.push_back(i+1<columns.size()?ggml_concat(g.ctx.p,columns[i],columns[i+1],1):columns[i]);
        columns=std::move(next);
    }
    return columns.front();
}
static T*recurrent(Graph&g,Block&b,const std::string&p,T*x,const Geometry&h,int n){
    auto*c=g.ctx.p;int d=h.state,hk=h.kheads,hv=h.vheads,channels=d*(2*hk+hv);
    auto*qkv=g.linear(b,p+"attn_qkv.weight",x);auto*z=g.linear(b,p+"attn_gate.weight",x);
    auto*beta=g.sigmoid(g.linear(b,p+"ssm_beta.weight",x));
    auto*alpha=ggml_add(c,g.linear(b,p+"ssm_alpha.weight",x),b.params.at(p+"ssm_dt.bias").w);
    auto*decay=ggml_exp(c,ggml_mul(c,ggml_softplus(c,alpha),b.params.at(p+"ssm_a").w));
    auto*w=b.params.at(p+"ssm_conv1d.weight").w;
    auto*convolved=g.efficient_sequence?nullptr:g.zeros(channels,n);std::vector<T*>convolution_columns;
    for(int t=0;t<n;++t){
        T*sum=nullptr;
        for(int lag=0;lag<h.kernel;++lag){int pos=t-h.kernel+1+lag;if(pos<0)continue;
            auto*weight=ggml_reshape_1d(c,ggml_cont(c,ggml_view_2d(c,w,1,channels,w->nb[1],size_t(lag)*4)),channels);
            auto*term=ggml_mul(c,column(g,qkv,pos),weight);sum=sum?ggml_add(c,sum,term):term;
        }
        need(sum,"Empty causal convolution");if(g.efficient_sequence)convolution_columns.push_back(sum);else convolved=place(g,convolved,sum,t);
    }
    if(g.efficient_sequence)convolved=join_columns(g,std::move(convolution_columns),channels);
    convolved=ggml_silu(c,convolved);
    auto*qt=ggml_view_3d(c,convolved,d,hk,n,d*4,channels*4,0);
    auto*kt=ggml_view_3d(c,convolved,d,hk,n,d*4,channels*4,d*hk*4);
    auto*vt=ggml_view_3d(c,convolved,d,hv,n,d*4,channels*4,d*hk*2*4);
    // RMS_NORM_BACK's CUDA implementation consumes dense rows. Preserve its
    // input layout explicitly, rather than relying on forward-only view support.
    qt=ggml_cont(c,qt);kt=ggml_cont(c,kt);
    // Nested token views must use the materialized V layout. GGML adjoint
    // buffers are dense, so retaining the parent Q/K/V channel stride here
    // would scatter a child's gradient beyond the V adjoint allocation.
    vt=ggml_cont(c,vt);
    qt=ggml_scale(c,ggml_rms_norm(c,qt,h.eps/d),1/std::sqrt(float(d)));
    kt=ggml_scale(c,ggml_rms_norm(c,kt,h.eps/d),1/std::sqrt(float(d)));
    if(hk!=hv){qt=ggml_repeat_4d(c,qt,d,hv,n,1);kt=ggml_repeat_4d(c,kt,d,hv,n,1);}
    auto*state=g.zeros(d,d,hv);auto*out=g.efficient_sequence?nullptr:g.zeros(d*hv,n);std::vector<T*>output_columns;
    for(int t=0;t<n;++t){
        auto*q=ggml_reshape_3d(c,ggml_cont(c,ggml_view_2d(c,qt,d,hv,qt->nb[1],size_t(t)*qt->nb[2])),d,1,hv);
        auto*k=ggml_reshape_3d(c,ggml_cont(c,ggml_view_2d(c,kt,d,hv,kt->nb[1],size_t(t)*kt->nb[2])),d,1,hv);
        auto*v=ggml_reshape_3d(c,ggml_cont(c,ggml_view_2d(c,vt,d,hv,vt->nb[1],size_t(t)*vt->nb[2])),d,1,hv);
        auto*dg=ggml_reshape_3d(c,column(g,decay,t),1,1,hv);
        auto*bt=ggml_reshape_3d(c,column(g,beta,t),1,1,hv);
        state=ggml_mul(c,state,dg);
        auto*pred=ggml_mul_mat(c,state,k);ggml_mul_mat_set_prec(pred,GGML_PREC_F32);
        auto*delta=ggml_mul(c,ggml_sub(c,v,pred),bt);
        auto*outer=ggml_mul(c,ggml_repeat_4d(c,k,d,d,hv,1),ggml_reshape_3d(c,delta,1,d,hv));
        state=ggml_add(c,state,outer);
        auto*y=ggml_mul_mat(c,state,q);ggml_mul_mat_set_prec(y,GGML_PREC_F32);
        y=ggml_scale(c,y,1/std::sqrt(float(d)));
        if(g.efficient_sequence)output_columns.push_back(ggml_reshape_1d(c,y,d*hv));else out=place(g,out,ggml_reshape_1d(c,y,d*hv),t);
    }
    if(g.efficient_sequence)out=join_columns(g,std::move(output_columns),d*hv);
    out=ggml_reshape_3d(c,out,d,hv,n);
    out=g.norm(out,b.params.at(p+"ssm_norm.weight").w,h.eps);
    out=ggml_mul(c,out,ggml_silu(c,ggml_reshape_3d(c,z,d,hv,n)));
    return g.linear(b,p+"ssm_out.weight",ggml_reshape_2d(c,out,d*hv,n));
}
static T*attention(Graph&g,Block&b,const std::string&p,T*x,const Geometry&h,int n,bool efficient_mask=false){
    auto*c=g.ctx.p;int d=h.head,hq=h.heads,hk=h.kvheads;
    auto*qg=g.linear(b,p+"attn_q.weight",x);
    auto*q=h.llama_dense?ggml_reshape_3d(c,qg,d,hq,n):ggml_cont(c,ggml_view_3d(c,qg,d,hq,n,d*2*4,d*2*hq*4,0));
    T*gate=h.llama_dense?nullptr:ggml_cont_2d(c,ggml_view_3d(c,qg,d,hq,n,d*2*4,d*2*hq*4,d*4),d*hq,n);
    auto*k=ggml_reshape_3d(c,g.linear(b,p+"attn_k.weight",x),d,hk,n);
    auto*v=ggml_reshape_3d(c,g.linear(b,p+"attn_v.weight",x),d,hk,n);
    if(!h.llama_dense){
        q=g.norm(q,b.params.at(p+"attn_q_norm.weight").w,h.eps);
        k=g.norm(k,b.params.at(p+"attn_k_norm.weight").w,h.eps);
    }
    std::vector<int32_t>positions(n*4);for(int i=0;i<n*4;++i)positions[i]=i%n;
    if(h.rope_type){
        auto*pos=g.indices(positions);
        int sections[4];std::copy(h.sections,h.sections+4,sections);
        q=ggml_rope_multi(c,q,pos,nullptr,h.rotary,sections,h.rope_type,h.context,h.freq,1,0,1,32,1);
        k=ggml_rope_multi(c,k,pos,nullptr,h.rotary,sections,h.rope_type,h.context,h.freq,1,0,1,32,1);
    }else{
        auto*single=g.indices(std::vector<int32_t>(positions.begin(),positions.begin()+n));
        q=ggml_rope_ext(c,q,single,nullptr,h.rotary,0,h.context,h.freq,1,0,1,32,1);
        k=ggml_rope_ext(c,k,single,nullptr,h.rotary,0,h.context,h.freq,1,0,1,32,1);
    }
    q=ggml_permute(c,q,0,2,1,3);k=ggml_permute(c,k,0,2,1,3);
    auto*scores=ggml_mul_mat(c,k,q);ggml_mul_mat_set_prec(scores,GGML_PREC_F32);
    // A constant additive causal mask has an ordinary softmax derivative and
    // avoids the pinned CUDA backend's unsupported DIAG_MASK_ZERO backward op.
    if(efficient_mask){
        // The same non-trainable causal mask serves every layer in this graph.
        // GGML's ordinary softmax adjoint includes this explicit scale, so no
        // detached history or externally supplied section gradient is needed.
        scores=ggml_soft_max_ext(c,scores,g.shared_causal_mask(n),1/std::sqrt(float(d)),0.0f);
        if(g.recompute_attention)g.attention_probabilities.push_back(scores);
    }else{
        std::vector<float>mask(n*n,0);for(int query=0;query<n;++query)for(int key=query+1;key<n;++key)mask[query*n+key]=-INFINITY;
        scores=ggml_soft_max(c,ggml_add(c,ggml_scale(c,scores,1/std::sqrt(float(d))),g.input(n,n,mask)));
    }
    auto*vp=ggml_cont(c,ggml_permute(c,v,1,2,0,3));
    auto*y=ggml_mul_mat(c,vp,scores);ggml_mul_mat_set_prec(y,GGML_PREC_F32);
    y=ggml_cont_2d(c,ggml_permute(c,y,0,2,1,3),d*hq,n);
    if(gate)y=ggml_mul(c,y,g.sigmoid(gate));return g.linear(b,p+"attn_output.weight",y);
}
static T*layer(Graph&g,Block&b,int index,T*x,const Geometry&h,int n,bool efficient_mask=false){
    auto*c=g.ctx.p;std::string p="blk."+std::to_string(index)+".";
    auto*y=g.norm(x,b.params.at(p+"attn_norm.weight").w,h.eps);
    y=(!h.llama_dense&&(index+1)%h.interval)?recurrent(g,b,p,y,h,n):attention(g,b,p,y,h,n,efficient_mask);
    auto*res=ggml_add(c,x,y);
    y=g.norm(res,b.params.at(p+(h.llama_dense?"ffn_norm.weight":"post_attention_norm.weight")).w,h.eps);
    auto*up=g.linear(b,p+"ffn_up.weight",y);auto*gate=g.linear(b,p+"ffn_gate.weight",y);
    y=g.linear(b,p+"ffn_down.weight",ggml_mul(c,up,ggml_silu(c,gate)));
    return ggml_add(c,res,y);
}

// The first executable gate is a real GGML gradient check through both layer
// types. Large-model loading/sharding is added only after this gate succeeds.
static void populate(Block&b,const Geometry&h,int i){
    std::string p="blk."+std::to_string(i)+".";
    auto add=[&](std::string n,int a,int c=1,bool linear=false){b.add(p+n,a,c,linear);};
    add("attn_norm.weight",h.hidden);add(h.llama_dense?"ffn_norm.weight":"post_attention_norm.weight",h.hidden);
    add("ffn_up.weight",h.hidden,h.ffn,true);add("ffn_gate.weight",h.hidden,h.ffn,true);add("ffn_down.weight",h.ffn,h.hidden,true);
    if(!h.llama_dense&&(i+1)%h.interval){
        int channels=h.state*(2*h.kheads+h.vheads);
        add("attn_qkv.weight",h.hidden,channels,true);add("attn_gate.weight",h.hidden,h.state*h.vheads,true);
        add("ssm_beta.weight",h.hidden,h.vheads,true);add("ssm_alpha.weight",h.hidden,h.vheads,true);
        add("ssm_dt.bias",h.vheads);add("ssm_a",h.vheads);add("ssm_conv1d.weight",h.kernel,channels);
        add("ssm_norm.weight",h.state);add("ssm_out.weight",h.state*h.vheads,h.hidden,true);
    }else{
        add("attn_q.weight",h.hidden,(h.llama_dense?1:2)*h.head*h.heads,true);add("attn_k.weight",h.hidden,h.head*h.kvheads,true);
        add("attn_v.weight",h.hidden,h.head*h.kvheads,true);add("attn_output.weight",h.head*h.heads,h.hidden,true);
        if(!h.llama_dense){add("attn_q_norm.weight",h.head);add("attn_k_norm.weight",h.head);}
    }
}
struct Chain {
    Geometry h;
    std::vector<std::unique_ptr<Device>> devices;
    std::vector<std::unique_ptr<Block>> blocks;
    bool full;int rank;int maximum_sequence=8192;bool efficient_sequence=false;bool dense_action_graph=false;bool selected_loss_head=false;bool recompute_attention=false;
    Chain(const Geometry&geometry,const std::vector<std::string>&names,bool train_full,int r,const std::vector<int>&placement={}):h(geometry),full(train_full),rank(r){
        need(!names.empty()&&rank>0&&rank<=4096,"Explicit devices and bounded positive rank required");
        need(std::set<std::string>(names.begin(),names.end()).size()==names.size(),"Duplicate training devices are forbidden");
        need(names.size()==1||std::find(names.begin(),names.end(),"CPU")==names.end(),"CPU training uses one CPU backend; mixed CPU/CUDA placement is not qualified");
        for(auto&name:names)devices.push_back(std::make_unique<Device>(name));
        need(placement.empty()||placement.size()==size_t(h.layers+2),"Explicit placement must cover embedding, every layer and head");
        for(int i=0;i<h.layers+2;++i){
            const int target=placement.empty()?i%devices.size():placement[i];
            need(target>=0&&target<int(devices.size()),"Explicit block placement names an unavailable device");
            blocks.push_back(std::make_unique<Block>(*devices[target],full,rank));
        }
        blocks.front()->add("token_embd.weight",h.hidden,h.vocab,false);
        for(int i=0;i<h.layers;++i)populate(*blocks[i+1],h,i);
        blocks.back()->add("output_norm.weight",h.hidden,1,false);
        blocks.back()->add("output.weight",h.hidden,h.vocab,true);
    }
    void allocate(){for(auto&b:blocks){b->allocate();b->initialize_adapters();}}
    void zero(){for(auto&b:blocks)b->zero();}
    std::vector<float> embed(const std::vector<int32_t>&tokens,const std::vector<float>*up=nullptr){
        auto&b=*blocks.front();Graph g(b.device);auto*out=ggml_get_rows(g.ctx.p,b.params.at("token_embd.weight").w,g.indices(tokens));
        if(up&&full){auto*dy=g.input(h.hidden,tokens.size(),*up);g.backward(ggml_sum(g.ctx.p,ggml_mul(g.ctx.p,out,dy)),b);}else g.forward(out);
        g.compute();return read_tensor(out);
    }
    std::vector<float> body(int i,const std::vector<float>&x,int n,const std::vector<float>*up=nullptr){
        auto&b=*blocks[i+1];Graph g(b.device);auto*in=g.input(h.hidden,n,x);if(up)ggml_set_param(in);
        auto*out=layer(g,b,i,in,h,n);
        if(up){auto*dy=g.input(h.hidden,n,*up);g.backward(ggml_sum(g.ctx.p,ggml_mul(g.ctx.p,out,dy)),b);}else g.forward(out);
        g.compute();return read_tensor(up?ggml_graph_get_grad(g.g,in):out);
    }
    std::pair<float,std::vector<float>> head(const std::vector<float>&x,const json&sample,bool backward,float weight){
        auto&b=*blocks.back();int n=sample.at("tokens").size();Graph g(b.device);auto*c=g.ctx.p;
        auto*in=g.input(h.hidden,n,x);if(backward)ggml_set_param(in);
        auto*norm=g.norm(in,b.params.at("output_norm.weight").w,h.eps);auto*logits=g.linear(b,"output.weight",norm);
        auto targets=sample.at("targets").get<std::vector<int32_t>>();auto mask=sample.at("loss_mask").get<std::vector<bool>>();
        need(int(targets.size())==n&&int(mask.size())==n,"Misaligned targets/mask");
        T*loss=nullptr;int selected=0;
        for(int t=0;t<n;++t)if(mask[t]){
            need(targets[t]>=0&&targets[t]<h.vocab,"Invalid target ID");
            std::vector<float>labels(h.vocab,0);labels[targets[t]]=1;
            auto*ce=ggml_cross_entropy_loss(c,column(g,logits,t),g.input(h.vocab,1,labels));
            loss=loss?ggml_add(c,loss,ce):ce;++selected;
        }
        need(selected>0,"Empty completion loss");loss=ggml_scale(c,loss,weight/selected);
        if(backward)g.backward(loss,b);else g.forward(loss);g.compute();
        float value=read_tensor(loss)[0]/weight;need(std::isfinite(value),"Nonfinite native loss");
        return {value,backward?read_tensor(ggml_graph_get_grad(g.g,in)):std::vector<float>()};
    }
    float experimental_section_sample(const json&sample,bool backward,float weight=1){
        auto tokens=sample.at("tokens").get<std::vector<int32_t>>();need(tokens.size()>=2&&tokens.size()<=8192,"Bounded sequence required");
        for(auto t:tokens)need(t>=0&&t<h.vocab,"Invalid input token");
        std::vector<std::vector<float>>saved;saved.push_back(embed(tokens));
        for(int i=0;i<h.layers;++i)saved.push_back(body(i,saved.back(),tokens.size()));
        auto result=head(saved.back(),sample,backward,weight);
        if(backward){auto dy=std::move(result.second);for(int i=h.layers-1;i>=0;--i)dy=body(i,saved[i],tokens.size(),&dy);if(full)embed(tokens,&dy);}
        return result.first;
    }
    float standard_sample(const json&sample,bool backward,float weight=1,std::vector<float>*observed_logits=nullptr){
        auto tokens=sample.at("tokens").get<std::vector<int32_t>>();int n=tokens.size();need(n>=2&&n<=maximum_sequence,"Bounded sequence required");
        for(auto t:tokens)need(t>=0&&t<h.vocab,"Invalid input token");
        std::vector<Device*>ds;for(auto&d:devices)ds.push_back(d.get());Graph g(ds,efficient_sequence?Graph::bounded_capacity(n,h.layers,h.llama_dense,dense_action_graph):Graph::default_capacity,efficient_sequence);auto*c=g.ctx.p;
        g.recompute_attention=recompute_attention;
        auto*x=ggml_get_rows(c,blocks.front()->params.at("token_embd.weight").w,g.indices(tokens));g.stage(x,blocks.front()->device);
        for(int i=0;i<h.layers;++i){x=layer(g,*blocks[i+1],i,x,h,n,selected_loss_head);g.stage(x,blocks[i+1]->device);}
        auto targets=sample.at("targets").get<std::vector<int32_t>>();auto mask=sample.at("loss_mask").get<std::vector<bool>>();
        need(int(targets.size())==n&&int(mask.size())==n,"Misaligned targets/mask");
        // RMS norm and the output projection operate independently per hidden
        // column. Gather only supervised columns before the large vocabulary
        // projection; ordinary gather backward scatters their adjoints into
        // the full hidden sequence. Attention and its history stay attached.
        // A requested full-logit diagnostic retains the original V-by-T API.
        const bool selected_projection=selected_loss_head&&observed_logits==nullptr;
        if(selected_projection){
            std::vector<int32_t>positions;for(int t=0;t<n;++t)if(mask[t])positions.push_back(t);
            need(!positions.empty(),"Empty completion loss");
            x=ggml_get_rows(c,x,g.indices(positions));
        }
        auto&head=*blocks.back();x=g.norm(x,head.params.at("output_norm.weight").w,h.eps);auto*logits=g.linear(head,"output.weight",x);g.stage(logits,head.device);
        T*loss=nullptr;int selected=0;
        for(int t=0;t<n;++t)if(mask[t]){need(targets[t]>=0&&targets[t]<h.vocab,"Invalid target");std::vector<float>labels(h.vocab,0);labels[targets[t]]=1;
            auto*ce=ggml_cross_entropy_loss(c,column(g,logits,selected_projection?selected:t),g.input(h.vocab,1,labels));loss=loss?ggml_add(c,loss,ce):ce;++selected;}
        need(selected>0,"Empty completion loss");loss=ggml_scale(c,loss,weight/selected);g.stage(loss,head.device);
        if(backward)g.backward(loss,blocks);
        if(efficient_sequence)std::cerr<<"LONG_GRAPH nodes="<<ggml_graph_n_nodes(g.g)<<" capacity="<<g.capacity<<" metadata="<<Graph::metadata_bytes(g.capacity)<<std::endl;
        g.compute();
        if(observed_logits)*observed_logits=read_tensor(logits);
        float value=read_tensor(loss)[0]/weight;need(std::isfinite(value),"Nonfinite standard loss");return value;
    }
    json gradients(){
        json stats=json::array();
        for(size_t i=0;i<blocks.size();++i){auto&b=*blocks[i];Graph g(b.device);std::vector<T*>sums;std::vector<std::string>names;
            for(auto[w,dw]:b.trainable()){auto*s=ggml_sum(g.ctx.p,ggml_sqr(g.ctx.p,dw));g.forward(s);sums.push_back(s);names.push_back(w->name);}
            if(sums.empty())continue;g.compute();
            for(size_t j=0;j<sums.size();++j){float v=read_tensor(sums[j])[0];need(std::isfinite(v)&&v>=0,"Nonfinite gradient "+names[j]);stats.push_back({{"name",names[j]},{"l2",std::sqrt(v)},{"device",b.device.name},{"block",i}});}
        }
        return stats;
    }
    void update(float learning_rate){
        need(learning_rate>0&&std::isfinite(learning_rate),"Positive finite learning rate required");
        for(auto&bp:blocks){auto&b=*bp;auto params=b.trainable();if(params.empty())continue;
            Graph g(b.device);auto*opt=g.input(2,1,{learning_rate,0});
            for(auto[w,dw]:params)g.forward(ggml_opt_step_sgd(g.ctx.p,w,dw,opt));g.compute();
        }
    }
    void randomize(){
        std::mt19937 rng(241);std::normal_distribution<float>normal(0,.15f);
        for(auto&b:blocks)for(auto&[name,p]:b->params){std::vector<float>v(ggml_nelements(p.w));for(auto&x:v)x=normal(rng);
            if(name.find("norm.weight")!=std::string::npos)for(auto&x:v)x+=1;
            if(name.find("ssm_a")!=std::string::npos)for(auto&x:v)x=-std::exp(x);put(p.w,v);
        }
    }
};
static void validate_rank_profile(const json&config){
    bool extended=config.contains("lora_rank_profile");
    if(extended)need(config.at("lora_rank_profile")=="extended-4096-v1"&&config.value("mode",std::string())=="lora","Unknown or incompatible extended rank profile");
    need(config.value("rank",4)>0&&config.value("rank",4)<=(extended?4096:256),"Explicit bounded rank profile required");
}
#include "native_optimizer.h"
#include "optimizer_state.h"

static json optimizer_diagnostic(const json&request){
    auto c=OptimizerConfig::parse(request);need(c.kind!="sgd","Adaptive optimizer diagnostic requires AdamW or Muon");
    Device device(request.value("backend",std::string("CPU")));Block block(device,true,2);
    const auto&parameters=request.at("parameters");need(parameters.is_array()&&!parameters.empty()&&parameters.size()<=32,"Bounded diagnostic parameters required");
    auto finite=[](const std::vector<float>&v){return std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);});};
    for(const auto&p:parameters){std::string name=p.at("name");auto shape=p.at("shape").get<std::vector<int>>();
        need(!name.empty()&&name.size()<48&&!block.params.count(name)&&shape.size()==2&&shape[0]>0&&shape[0]<=32&&shape[1]>0&&shape[1]<=32,"Bounded unique diagnostic tensor required");
        block.add(name,shape[0],shape[1],false);
    }
    block.allocate();for(const auto&p:parameters){auto values=p.at("values").get<std::vector<float>>();need(finite(values),"Finite diagnostic weights required");put(block.params.at(p.at("name").get<std::string>()).w,values);}
    NativeOptimizer optimizer({&block},c);optimizer.allocate();json reports=json::array();
    const auto&steps=request.at("gradients");need(steps.is_array()&&!steps.empty()&&steps.size()<=32,"Bounded diagnostic steps required");
    for(const auto&step:steps){need(step.is_object()&&step.size()==block.params.size(),"Complete diagnostic gradient map required");
        for(auto&[name,p]:block.params){auto values=step.at(name).get<std::vector<float>>();need(finite(values),"Finite diagnostic gradients required");put(p.grad,values);}
        json row=optimizer.step();row["parameters"]=json::object();
        for(auto&b:optimizer.blocks)for(auto&state:b->states){auto weights=read_tensor(state.w),m=read_tensor(state.m);need(finite(weights)&&finite(m),"Nonfinite optimizer diagnostic output");
            row["parameters"][state.w->name]={{"weights",weights},{"m",m}};
            if(state.v){auto v=read_tensor(state.v);need(finite(v),"Nonfinite optimizer second moment");row["parameters"][state.w->name]["v"]=v;}}
        reports.push_back(row);
    }
    return {{"status","MECHANICS_EXECUTED"},{"scope","bounded native optimizer tensors; no language-model training"},{"config",c.canonical()},{"backend",device.name},{"groups",optimizer.groups()},{"steps",reports},{"promoted",false}};
}

static json chain_test(const std::vector<std::string>&names,bool efficient=false,bool llama_dense=false,bool diagnostic=false){
    Geometry h;h.llama_dense=llama_dense;if(llama_dense)h.interval=1;json reports=json::array();
    json example={{"tokens",{0,1,2,3}},{"targets",{1,2,3,4}},{"loss_mask",{false,true,true,true}}};
    for(bool full:{true,false}){
        Chain m(h,names,full,2);m.efficient_sequence=efficient;m.allocate();m.randomize();m.zero();
        std::vector<float>logits;float before=m.standard_sample(example,true,1,diagnostic?&logits:nullptr);
        json fixture=json::object();
        if(diagnostic){
            fixture={{"example",example},{"logits",logits},{"geometry",{{"hidden",h.hidden},{"heads",h.heads},{"kvheads",h.kvheads},{"head",h.head},{"layers",h.layers},{"rotary",h.rotary},{"freq",h.freq},{"eps",h.eps}}},{"parameters",json::object()}};
            if(!full){
                fixture["base_parameters"]=json::object();
                for(auto&b:m.blocks)for(auto&entry:b->params){auto*w=entry.second.w;fixture["base_parameters"][entry.first]={{"shape",{w->ne[0],w->ne[1]}},{"values",read_tensor(w)}};}
            }
            for(auto&b:m.blocks)for(auto[w,dw]:b->trainable())fixture["parameters"][w->name]={{"shape",{w->ne[0],w->ne[1]}},{"values",read_tensor(w)},{"gradient",read_tensor(dw)}};
        }
        if(diagnostic&&full)std::cerr<<"LLAMA_FULL_FIXTURE "<<json({{"before",before},{"fixture",fixture}}).dump()<<std::endl;
        auto gradients=m.gradients();
        if(full){auto grad=read_tensor(m.blocks.front()->params.at("token_embd.weight").grad);double norm=0;for(int i=0;i<h.hidden;++i)norm+=double(grad[i])*grad[i];need(norm>1e-16,"Masked prompt context lost its gradient");}
        // Check one parameter direction in every stage of the whole chain.
        double worst=0;int checks=0;std::mt19937 rng(98);std::normal_distribution<float>normal(0,1);
        for(auto&b:m.blocks){auto ps=b->trainable();if(ps.empty())continue;
            auto[w,dw]=ps.back();auto values=read_tensor(w),grad=read_tensor(dw);
            std::vector<float>direction(values.size());double norm=0;for(auto&v:direction){v=normal(rng);norm+=v*v;}norm=std::sqrt(norm);for(auto&v:direction)v/=norm;
            double analytic=0;for(size_t j=0;j<values.size();++j)analytic+=double(direction[j])*grad[j];
            constexpr float eps=.003f;auto changed=values;
            for(size_t j=0;j<values.size();++j)changed[j]=values[j]+eps*direction[j];put(w,changed);float plus=m.standard_sample(example,false);
            for(size_t j=0;j<values.size();++j)changed[j]=values[j]-eps*direction[j];put(w,changed);float minus=m.standard_sample(example,false);put(w,values);
            double numeric=(plus-minus)/(2*eps),error=std::abs(numeric-analytic);worst=std::max(worst,error);
            need(error<.0004+.03*std::abs(numeric),"Chain directional gradient mismatch "+std::string(w->name));++checks;
        }
        // Check accumulation itself, independently of the Python batch helper:
        // two half-weight reverse passes must equal the mean of separate grads.
        std::vector<std::pair<T*,T*>>all;for(auto&b:m.blocks){auto ps=b->trainable();all.insert(all.end(),ps.begin(),ps.end());}
        std::vector<std::vector<float>>first,second;for(auto[w,dw]:all)first.push_back(read_tensor(dw));
        json other={{"tokens",{3,2,1,0}},{"targets",{2,1,0,6}},{"loss_mask",{true,false,true,true}}};
        m.zero();m.standard_sample(other,true);for(auto[w,dw]:all)second.push_back(read_tensor(dw));
        m.zero();m.standard_sample(example,true,.5f);m.standard_sample(other,true,.5f);
        double batch_error=0;size_t batch_scalars=0;
        for(size_t i=0;i<all.size();++i){auto actual=read_tensor(all[i].second);
            for(size_t j=0;j<actual.size();++j){double expected=(double(first[i][j])+second[i][j])*.5,error=std::abs(actual[j]-expected);
                batch_error=std::max(batch_error,error);++batch_scalars;need(error<=1e-6+1e-4*std::abs(expected),"Native gradient accumulation mismatch");}}
        // The tiny ordinary-Llama full fixture has high curvature: .01 overshoots
        // with independently correct FP64 gradients. This fixed test rate is not
        // a production training default or a relaxed gradient tolerance.
        const float test_rate=llama_dense&&full?.001f:.01f;
        m.zero();m.standard_sample(example,true);m.update(test_rate);m.zero();float after=m.standard_sample(example,false);
        if(llama_dense)std::cerr<<"LLAMA_UPDATE_DIAGNOSTIC "<<json({{"mode",full?"full":"lora"},{"before",before},{"after",after},{"gradients",gradients}}).dump()<<std::endl;
        need(after<before,"Tiny-chain update did not reduce objective in "+std::string(full?"full":"lora"));
        reports.push_back({{"mode",full?"full":"lora"},{"before",before},{"after",after},{"stage_directions",checks},{"worst_absolute_error",worst},{"batch_scalar_gradients",batch_scalars},{"batch_gradient_max_error",batch_error},{"gradients",gradients}});
        if(diagnostic)reports.back()["fixture"]=fixture;
        if(llama_dense)reports.back()["learning_rate"]=test_rate;
    }
    return {{"status","PASS"},{"devices",names},{"scope",llama_dense?"tiny complete ordinary Llama chain; not real-model qualification":"tiny complete hybrid chain; model weights have not been trained"},{"reports",reports}};
}
static json self_test(const std::string&backend,bool diagnostic=false,bool llama_dense=false){
    Device d(backend);Geometry h;h.llama_dense=llama_dense;if(llama_dense)h.interval=1;std::mt19937 rng(183);std::normal_distribution<float>normal(0,.15f);
    json records=json::array();
    for(int which=0;which<2;++which){
        Block b(d,true,2);populate(b,h,which);b.allocate();
        for(auto&[name,p]:b.params){std::vector<float>v(ggml_nelements(p.w));for(auto&x:v)x=normal(rng);
            if(name.find("norm.weight")!=std::string::npos)for(auto&x:v)x+=1;
            if(name.find("ssm_a")!=std::string::npos)for(auto&x:v)x=-std::exp(x);
            put(p.w,v);
        }
        b.zero();int n=4;std::vector<float>x(h.hidden*n),dy(x.size());for(auto&v:x)v=normal(rng);for(auto&v:dy)v=normal(rng);
        auto evaluate=[&](bool backward){
            Graph g(d);auto*in=g.input(h.hidden,n,x);if(backward)ggml_set_param(in);
            auto*out=layer(g,b,which,in,h,n);auto*up=g.input(h.hidden,n,dy);auto*loss=ggml_sum(g.ctx.p,ggml_mul(g.ctx.p,out,up));
            if(backward)g.backward(loss,b);else g.forward(loss);g.compute();return read_tensor(loss)[0];
        };
        float baseline=evaluate(true);double worst=0;int checks=0;json directions=json::array();int failures=0;
        for(auto&[name,p]:b.params){
            auto values=read_tensor(p.w),grad=read_tensor(p.grad);
            // A direction through every tensor; predeclared epsilon and bounds.
            std::vector<float>direction(values.size());for(auto&v:direction)v=normal(rng);
            double norm=0;for(float v:direction)norm+=double(v)*v;norm=std::sqrt(norm);for(auto&v:direction)v/=norm;
            double analytic=0;for(size_t j=0;j<values.size();++j)analytic+=double(grad[j])*direction[j];
            constexpr float eps=.002f;auto changed=values;
            for(size_t j=0;j<values.size();++j)changed[j]=values[j]+eps*direction[j];put(p.w,changed);float plus=evaluate(false);
            for(size_t j=0;j<values.size();++j)changed[j]=values[j]-eps*direction[j];put(p.w,changed);float minus=evaluate(false);put(p.w,values);
            double numeric=(plus-minus)/(2*eps),error=std::abs(numeric-analytic);worst=std::max(worst,error);
            bool passed=error<.0003+.02*std::abs(numeric);failures+=!passed;
            if(diagnostic)directions.push_back({{"name",name},{"analytic",analytic},{"numeric",numeric},{"plus",plus},{"minus",minus},{"gradient",grad},{"passed",passed}});
            if(!diagnostic)need(passed,"Directional gradient mismatch "+name+" analytic="+std::to_string(analytic)+" numeric="+std::to_string(numeric));++checks;
        }
        records.push_back({{"layer",which},{"tensor_directions",checks},{"baseline",baseline},{"worst_absolute_error",worst}});
        if(diagnostic){
            records.back()["directions"]=directions;records.back()["failures"]=failures;
            json weights=json::object();for(auto&[name,p]:b.params)weights[name]={{"shape",{p.w->ne[0],p.w->ne[1]}},{"values",read_tensor(p.w)}};
            records.back()["fixture"]={{"input",x},{"upstream",dy},{"tokens",n},{"weights",weights}};
            if(llama_dense)records.back()["fixture"]["geometry"]={{"head",h.head},{"heads",h.heads},{"kvheads",h.kvheads},{"rotary",h.rotary},{"freq",h.freq},{"eps",h.eps}};
        }
        std::cerr<<"LAYER_GRADIENT_GATE "<<records.back().dump()<<std::endl;
    }
    bool passed=true;for(auto&r:records)if(r.value("failures",0))passed=false;
    return {{"status",passed?"PASS":"FAIL"},{"backend",backend},{"scope",llama_dense?"tiny ordinary Llama attention layer VJPs; not full model qualification":"tiny recurrent and attention layer VJPs; not full model qualification"},{"checks",records}};
}
static json inspect_model(const std::string&path){
    ggml_context*ctx=nullptr;auto*f=gguf_init_from_file(path.c_str(),{true,&ctx});need(f,"Cannot read GGUF");
    json meta=json::object(),tensors=json::array();
    for(int64_t i=0;i<gguf_get_n_kv(f);++i){std::string key=gguf_get_key(f,i);if(key.rfind("wen1.",0)&&key.rfind("qwen35.",0)&&key.rfind("llama.",0)&&key!="general.architecture")continue;
        switch(gguf_get_kv_type(f,i)){
            case GGUF_TYPE_UINT32:meta[key]=gguf_get_val_u32(f,i);break;
            case GGUF_TYPE_INT32:meta[key]=gguf_get_val_i32(f,i);break;
            case GGUF_TYPE_FLOAT32:meta[key]=gguf_get_val_f32(f,i);break;
            case GGUF_TYPE_STRING:meta[key]=gguf_get_val_str(f,i);break;
            case GGUF_TYPE_ARRAY:{if(gguf_get_arr_type(f,i)==GGUF_TYPE_INT32){auto*a=(const int32_t*)gguf_get_arr_data(f,i);meta[key]=std::vector<int32_t>(a,a+gguf_get_arr_n(f,i));}break;}
            default:break;
        }
    }
    for(int64_t i=0;i<gguf_get_n_tensors(f);++i){std::string name=gguf_get_tensor_name(f,i);if(i>3&&name.rfind("blk.0.",0)&&name.rfind("blk.3.",0))continue;
        auto*ne=gguf_get_tensor_ne(f,i);tensors.push_back({{"name",name},{"shape",{ne[0],ne[1],ne[2],ne[3]}},{"type",ggml_type_name(gguf_get_tensor_type(f,i))}});
    }
    ggml_free(ctx);gguf_free(f);return {{"metadata",meta},{"tensors",tensors}};
}
struct GGUFSource {
    std::string path;ggml_context*ctx=nullptr;gguf_context*file=nullptr;
    explicit GGUFSource(const std::string&p):path(p){file=gguf_init_from_file(path.c_str(),{true,&ctx});need(file,"Cannot read source GGUF");}
    ~GGUFSource(){gguf_free(file);ggml_free(ctx);}
    std::vector<float>values(const std::string&name,bool ordinary_f16=false){
        int64_t i=gguf_find_tensor(file,name.c_str());need(i>=0,"Missing source tensor "+name);
        auto type=gguf_get_tensor_type(file,i);need(type==GGML_TYPE_F32||type==GGML_TYPE_BF16||(ordinary_f16&&type==GGML_TYPE_F16),"Native training requires F32/BF16 or qualified ordinary-Llama F16 weights: "+name);
        const auto*ne=gguf_get_tensor_ne(file,i);size_t count=ne[0]*ne[1]*ne[2]*ne[3];std::vector<float>out(count);
        std::ifstream stream(path,std::ios::binary);need(bool(stream),"Cannot open immutable source");
        stream.seekg(gguf_get_data_offset(file)+gguf_get_tensor_offset(file,i));
        if(type==GGML_TYPE_F32)stream.read(reinterpret_cast<char*>(out.data()),count*4);
        else if(type==GGML_TYPE_F16){std::vector<ggml_fp16_t>raw(count);stream.read(reinterpret_cast<char*>(raw.data()),count*2);
            ggml_fp16_to_fp32_row(raw.data(),out.data(),count);}
        else{std::vector<uint16_t>raw(count);stream.read(reinterpret_cast<char*>(raw.data()),count*2);
            for(size_t j=0;j<count;++j){uint32_t bits=uint32_t(raw[j])<<16;std::memcpy(&out[j],&bits,4);}}
        need(bool(stream),"Incomplete source tensor "+name);
        for(auto v:out)if(!std::isfinite(v))throw std::runtime_error("Nonfinite source tensor "+name);
        return out;
    }
    Geometry geometry(){
        Geometry h;auto arch=std::string(gguf_get_val_str(file,gguf_find_key(file,"general.architecture")));
        need(arch=="wen1"||arch=="qwen35"||arch=="llama","This trainer implements dense Wen/Qwen hybrid and ordinary Llama only");
        h.llama_dense=arch=="llama";
        auto integer=[&](const std::string&key){auto i=gguf_find_key(file,(arch+"."+key).c_str());need(i>=0,"Missing geometry "+key);return int(gguf_get_val_u32(file,i));};
        auto real=[&](const std::string&key){auto i=gguf_find_key(file,(arch+"."+key).c_str());need(i>=0,"Missing geometry "+key);return gguf_get_val_f32(file,i);};
        h.hidden=integer("embedding_length");h.ffn=integer("feed_forward_length");h.layers=integer("block_count");
        h.heads=integer("attention.head_count");h.kvheads=integer("attention.head_count_kv");h.head=integer("attention.key_length");
        h.context=integer("context_length");h.rotary=integer("rope.dimension_count");
        h.freq=real("rope.freq_base");h.eps=real("attention.layer_norm_rms_epsilon");
        if(h.llama_dense){
            h.interval=1;h.rope_type=GGML_ROPE_TYPE_NORMAL;
            need(integer("attention.value_length")==h.head&&h.hidden==h.heads*h.head,
                 "Ordinary Llama requires matching Q/K/V head dimensions");
            auto scaling=gguf_find_key(file,"llama.rope.scaling.type");
            need(scaling<0||std::string(gguf_get_val_str(file,scaling))=="none","Scaled Llama rotary training is not qualified");
            for(const auto&key:{"llama.embedding_scale","llama.attention.scale","llama.residual_scale","llama.logit_scale"})
                need(gguf_find_key(file,key)<0,"Additional Llama scaling is not qualified");
        }else{
            h.state=integer("ssm.state_size");h.vheads=integer("ssm.time_step_rank");h.kheads=integer("ssm.group_count");h.kernel=integer("ssm.conv_kernel");
            h.interval=integer("full_attention_interval");h.rope_type=GGML_ROPE_TYPE_IMROPE;
            auto sections=gguf_find_key(file,(arch+".rope.dimension_sections").c_str());need(sections>=0&&gguf_get_arr_n(file,sections)==4,"Four explicit rotary sections required");
            auto*s=(const int32_t*)gguf_get_arr_data(file,sections);std::copy(s,s+4,h.sections);
        }
        auto emb=gguf_find_tensor(file,"token_embd.weight");need(emb>=0,"Missing embeddings");h.vocab=gguf_get_tensor_ne(file,emb)[1];
        need(h.layers>0&&h.layers<=128&&h.hidden>0&&h.ffn>0&&h.head>0&&h.kvheads>0&&h.heads>0&&h.kheads>0&&h.interval>0&&h.context>=2&&h.rotary>0&&h.rotary<=h.head&&h.rotary%2==0&&std::isfinite(h.freq)&&h.freq>0&&std::isfinite(h.eps)&&h.eps>0,"Unsupported model geometry");
        need(h.state*h.vheads>0&&h.heads%h.kvheads==0&&h.vheads%h.kheads==0,"Unsupported attention grouping");return h;
    }
    void load(Chain&model){
        // Validate complete parameter coverage before allocating any model buffers.
        for(auto&b:model.blocks)for(auto&[name,p]:b->params){
            auto i=gguf_find_tensor(file,name.c_str());need(i>=0,"Missing active decoder parameter "+name);auto*ne=gguf_get_tensor_ne(file,i);
            need(ne[0]==p.w->ne[0]&&ne[1]==p.w->ne[1]&&ne[2]==1&&ne[3]==1,"Source geometry mismatch "+name);
            auto type=gguf_get_tensor_type(file,i);need(type==GGML_TYPE_F32||type==GGML_TYPE_BF16||(model.h.llama_dense&&type==GGML_TYPE_F16),"Unsupported trainable source dtype");
        }
        if(model.h.llama_dense){
            std::set<std::string>active;for(auto&b:model.blocks)for(auto&entry:b->params)active.insert(entry.first);
            need(active.size()==size_t(gguf_get_n_tensors(file)),"Ordinary Llama extra/tied parameter layouts are not qualified");
            for(int64_t i=0;i<gguf_get_n_tensors(file);++i)need(active.count(gguf_get_tensor_name(file,i))==1,"Unqualified extra Llama tensor");
        }
        model.allocate();
        for(size_t i=0;i<model.blocks.size();++i){auto&b=*model.blocks[i];for(auto&[name,p]:b.params)put(p.w,values(name,model.h.llama_dense));
            std::cerr<<"MODEL_BLOCK_LOADED "<<i<<" "<<b.device.name<<std::endl;}
    }
    void load_adapter(Chain&model,const std::string&adapter_path,const std::string&expected_base){
        need(!model.full,"Full-weight mode does not silently merge an adapter");
        GGUFSource adapter(adapter_path);auto key=gguf_find_key(adapter.file,"pcc.training.base_sha256");
        need(key>=0&&expected_base==gguf_get_val_str(adapter.file,key),"Training adapter/base identity mismatch");
        auto alpha=gguf_find_key(adapter.file,"adapter.lora.alpha");need(alpha>=0&&gguf_get_val_f32(adapter.file,alpha)==model.rank,"Adapter rank/scale mismatch");
        size_t count=0;
        for(auto&b:model.blocks)for(auto&[name,p]:b->params)if(p.a)for(auto*w:{p.a,p.b}){
            auto index=gguf_find_tensor(adapter.file,w->name);need(index>=0,"Missing warm-start adapter tensor "+std::string(w->name));auto*ne=gguf_get_tensor_ne(adapter.file,index);
            need(ne[0]==w->ne[0]&&ne[1]==w->ne[1]&&ne[2]==1&&ne[3]==1,"Warm-start adapter geometry mismatch");put(w,adapter.values(w->name));++count;
        }
        need(count==size_t(gguf_get_n_tensors(adapter.file)),"Unexpected warm-start adapter tensors");
    }
};
static json memory_plan(Chain&model,const json&config,bool inspect_only=false){
    validate_rank_profile(config);
    const auto optimizer_config=OptimizerConfig::parse(config);
    std::map<std::string,size_t>persistent,scratch,activations;
    size_t length=0,labels=0;for(auto&e:config.at("examples")){
        length=std::max(length,e.at("tokens").size());size_t count=0;
        for(auto&m:e.at("loss_mask"))if(m.get<bool>())++count;labels=std::max(labels,count);
    }
    const size_t head_length=model.selected_loss_head&&!config.contains("logits_output")?labels:length;
    const auto&h=model.h;
    for(size_t index=0;index<model.blocks.size();++index){auto&b=model.blocks[index];size_t bytes=0;for(auto&[name,p]:b->params)bytes+=ggml_nbytes(p.w);
        size_t train=0;for(auto[w,dw]:b->trainable())train+=ggml_nbytes(dw);
        for(auto&[name,p]:b->params)if(p.a)bytes+=ggml_nbytes(p.a)+ggml_nbytes(p.b);
        size_t optimizer_bytes=0;
        if(optimizer_config.kind!="sgd")for(auto[w,dw]:b->trainable())optimizer_bytes+=ggml_nbytes(w)*(optimizer_uses_muon(w,optimizer_config)?1:2);
        persistent[b->device.name]+=bytes+train+optimizer_bytes;scratch[b->device.name]=std::max(scratch[b->device.name],bytes*2);
        size_t active=0;
        if(index>0&&index+1<model.blocks.size()){
            active=length*size_t(h.ffn)*4*20;
            if(!h.llama_dense&&index%h.interval)active+=length*size_t(h.state)*h.state*h.vheads*4*16;
            else active+=size_t(h.heads)*length*length*4*12;
        }else if(index+1==model.blocks.size())active=head_length*size_t(h.vocab)*4*12;
        activations[b->device.name]+=active;
    }
    size_t graph_host=0;
    if(model.efficient_sequence){
        size_t nodes=Graph::bounded_capacity(length,h.layers,h.llama_dense,model.dense_action_graph);
        // Metadata, scheduler tables/placements, host masks and input copies.
        graph_host=Graph::metadata_bytes(nodes)+nodes*128+length*length*8+head_length*size_t(h.vocab)*8;
        // Cross-entropy column adjoints and accumulation are explicitly bounded.
        activations[model.blocks.back()->device.name]+=labels*head_length*size_t(h.vocab)*8;
        if(model.devices.size()>1){
            // Pinned GGML scheduler reserves at most one split/node with 30
            // inputs. Include its worst-case host tables/tensor descriptors.
            graph_host+=nodes*(128*ggml_tensor_overhead()+512);
        }
        if(model.devices.size()==1&&model.devices.front()->name=="CPU")activations["CPU"]+=graph_host;
        else{
            std::ifstream meminfo("/proc/meminfo");std::string line;size_t available=0;
            while(std::getline(meminfo,line))if(line.rfind("MemAvailable:",0)==0){available=std::stoull(line.substr(13))*1024;break;}
            const size_t host_reserve=config.value("host_reserve_bytes",size_t(8ull<<30));
            need(available>0&&graph_host+host_reserve<=available,"Host graph metadata admission refused");
        }
    }
    json plans=json::array();size_t reserve=config.value("reserve_bytes",size_t(4ull<<30));
    for(auto&d:model.devices){size_t free=0,total=0;ggml_backend_dev_memory(ggml_backend_get_device(d->backend),&free,&total);
        if(d->name=="CPU"){
            // The pinned GGML CPU backend reports total RAM as free on Linux.
            // Admission must respect current host pressure instead.
            std::ifstream meminfo("/proc/meminfo");std::string line;free=0;
            while(std::getline(meminfo,line))if(line.rfind("MemAvailable:",0)==0){free=std::stoull(line.substr(13))*1024;break;}
            need(free>0,"Cannot establish available host memory for CPU training");
        }
        const size_t conservative=persistent[d->name]+scratch[d->name]+activations[d->name]+reserve;
        const bool allocator=config.value("memory_profile",std::string("conservative-v1"))=="allocator-v1";
        const size_t fixed=persistent[d->name]+(d->name=="CPU"?graph_host:0);
        size_t estimate=allocator?fixed+scratch[d->name]+reserve:conservative;
        size_t cap=config.contains("device_budget_bytes")?config.at("device_budget_bytes").at(d->name).get<size_t>():free;
        if(!inspect_only)need(estimate<=free&&estimate<=cap,"Training memory admission refused on "+d->name);
        plans.push_back({{"device",d->name},{"free",free},{"total",total},{"persistent",persistent[d->name]},{"scratch_allowance",scratch[d->name]},{"activation_allowance",activations[d->name]},{"host_graph_allowance",graph_host},{"reserve",reserve},{"admission_estimate",estimate}});
        if(inspect_only)plans.back()["admitted"]=estimate<=free&&estimate<=cap;
        if(allocator||optimizer_config.kind!="sgd"){
            plans.back()["admission_stage"]="persistent-and-host; graph checked before allocation";
            plans.back()["conservative_estimate"]=conservative;
            d->allocation_guard=true;d->fixed_bytes=fixed;d->scratch_bytes=scratch[d->name];d->reserve_bytes=reserve;d->budget_bytes=cap;
            d->host_reserve_bytes=config.value("host_reserve_bytes",size_t(8ull<<30));
        }
    }
    return plans;
}
static void write_all(int fd,const void*bytes,size_t count){auto*p=(const char*)bytes;while(count){auto n=::write(fd,p,count);need(n>0,"Candidate write failed");p+=n;count-=n;}}
static void save_candidate(Chain&model,GGUFSource&source,const std::string&path,const std::string&base_sha256){
    need(!std::filesystem::exists(path),"Candidate already exists");
    Context metadata(8*1024*1024);auto*out=gguf_init_empty();need(out,"GGUF output allocation failed");
    std::vector<T*>tensors;std::vector<std::pair<T*,T*>>mapping;
    gguf_set_val_str(out,"pcc.training.base_sha256",base_sha256.c_str());
    if(model.full){
        gguf_set_kv(out,source.file);gguf_set_val_u32(out,"general.file_type",0);
        // Full mode trains the source's active decoder parameters directly.
        // Extra inactive tensors are preserved unchanged, never called trained.
        for(int64_t i=0;i<gguf_get_n_tensors(source.file);++i){std::string name=gguf_get_tensor_name(source.file,i);T*parameter=nullptr;
            for(auto&b:model.blocks){auto it=b->params.find(name);if(it!=b->params.end()){parameter=it->second.w;break;}}
            auto*original=ggml_get_tensor(source.ctx,name.c_str());need(original,"Missing source metadata tensor");
            T*desc=parameter?ggml_new_tensor(metadata.p,GGML_TYPE_F32,4,parameter->ne):ggml_dup_tensor(metadata.p,original);
            ggml_set_name(desc,name.c_str());gguf_add_tensor(out,desc);tensors.push_back(desc);mapping.push_back({desc,parameter});
        }
    }else{
        auto architecture=gguf_get_val_str(source.file,gguf_find_key(source.file,"general.architecture"));
        gguf_set_val_str(out,"general.architecture",architecture);gguf_set_val_str(out,"general.type","adapter");
        gguf_set_val_str(out,"adapter.type","lora");gguf_set_val_f32(out,"adapter.lora.alpha",float(model.rank));
        for(auto&b:model.blocks)for(auto&[name,p]:b->params)if(p.a)for(auto*w:{p.a,p.b}){
            auto*desc=ggml_dup_tensor(metadata.p,w);ggml_set_name(desc,w->name);gguf_add_tensor(out,desc);tensors.push_back(desc);mapping.push_back({desc,w});
        }
    }
    gguf_set_val_str(out,"pcc.training.base_sha256",base_sha256.c_str());
    int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);need(fd>=0,"Cannot create immutable candidate");
    try{
        size_t size=gguf_get_meta_size(out);std::vector<char>header(size);gguf_get_meta_data(out,header.data());write_all(fd,header.data(),header.size());size_t position=header.size();
        for(size_t i=0;i<mapping.size();++i){auto[desc,parameter]=mapping[i];size_t offset=header.size()+gguf_get_tensor_offset(out,i);
            if(position<offset){std::vector<char>pad(offset-position,0);write_all(fd,pad.data(),pad.size());position=offset;}
            if(parameter){auto values=read_tensor(parameter);write_all(fd,values.data(),values.size()*4);position+=values.size()*4;}
            else{
                auto old=gguf_find_tensor(source.file,desc->name);size_t bytes=gguf_get_tensor_size(source.file,old);std::ifstream in(source.path,std::ios::binary);
                in.seekg(gguf_get_data_offset(source.file)+gguf_get_tensor_offset(source.file,old));std::vector<char>chunk(1<<20);
                while(bytes){size_t n=std::min(bytes,chunk.size());in.read(chunk.data(),n);need(bool(in),"Source preservation read failed");write_all(fd,chunk.data(),n);bytes-=n;position+=n;}
            }
        }
        need(::fsync(fd)==0,"Candidate fsync failed");::close(fd);fd=-1;
    }catch(...){if(fd>=0)::close(fd);gguf_free(out);throw;}
    gguf_free(out);
}
static json merge_adapter_model(const json&config){
    validate_rank_profile(config);
    const int deadline=config.value("deadline_seconds",3600);need(deadline>=1&&deadline<=3600,"Bounded merge lifecycle deadline required");alarm(unsigned(deadline));
    const std::string base=config.at("model"),adapter=config.at("initial_adapter"),output=config.at("candidate");
    need(native_file_sha256(base)==config.at("base_sha256")&&native_file_sha256(adapter)==config.at("initial_adapter_sha256"),"Pinned base/adapter hash mismatch");
    need(!std::filesystem::exists(output)&&std::filesystem::absolute(output)!=std::filesystem::absolute(base)&&std::filesystem::absolute(output)!=std::filesystem::absolute(adapter),"Exclusive merged output required");
    auto names=config.at("devices").get<std::vector<std::string>>();for(auto&name:names)if(name!="CPU"){load_cuda();break;}
    GGUFSource source(base);Chain model(source.geometry(),names,false,config.at("rank"));
    need(model.h.llama_dense,"Merged adapter export currently qualifies ordinary Llama only");
    need(config.value("sequence_profile",std::string())=="dense-llama-short-v1","Explicit ordinary Llama profile required");
    model.maximum_sequence=512;model.efficient_sequence=true;
    auto plan=memory_plan(model,config,false); // Enforces current memory/cap/reserve before allocation.
    source.load(model);source.load_adapter(model,adapter,config.at("base_sha256"));
    size_t merged=0;
    for(auto&b:model.blocks)for(auto&entry:b->params){auto&p=entry.second;if(!p.a)continue;
        Graph graph(b->device);auto*ctx=graph.ctx.p;
        auto*delta=ggml_mul_mat(ctx,ggml_cont(ctx,ggml_transpose(ctx,p.a)),p.b);ggml_mul_mat_set_prec(delta,GGML_PREC_F32);
        auto*value=ggml_add(ctx,p.w,delta);graph.forward(value);graph.compute();put(p.w,read_tensor(value));++merged;
    }
    // Reuse the native full-GGUF writer. Frozen tensors are also saved as F32;
    // inference never rounds this comparator back through F16 or a quant.
    model.full=true;save_candidate(model,source,output,config.at("base_sha256"));
    need(native_file_sha256(base)==config.at("base_sha256")&&native_file_sha256(adapter)==config.at("initial_adapter_sha256"),"Merge input changed");
    return {{"schema",1},{"native",true},{"status","MERGED_NOT_EVALUATED"},{"mode","full"},{"storage","F32"},{"merged_matrices",merged},{"rank",model.rank},{"alpha",model.rank},{"scale",1.0},{"base_sha256",config.at("base_sha256")},{"adapter_sha256",config.at("initial_adapter_sha256")},{"candidate",output},{"candidate_sha256",native_file_sha256(output)},{"promoted",false}};
}
static json concat_test(const std::string&name){
    Device device(name);json checks=json::array();
    for(int dim=0;dim<4;++dim){
        Block block(device,true,1);std::vector<std::vector<float>>values;
        for(int part=0;part<2;++part){
            int64_t shape[4]={3,2,2,1};shape[dim]=part?3:2;
            auto&p=block.params["part"+std::to_string(part)];
            p.w=ggml_new_tensor(block.ctx.p,GGML_TYPE_F32,4,shape);ggml_set_param(p.w);
            p.grad=ggml_dup_tensor(block.ctx.p,p.w);
            std::vector<float>v(ggml_nelements(p.w));for(size_t i=0;i<v.size();++i)v[i]=.01f*(i+1+part*100);
            values.push_back(v);
        }
        block.allocate();int index=0;for(auto&[key,p]:block.params){auto&v=values[index++];ggml_backend_tensor_set(p.w,v.data(),0,v.size()*4);ggml_backend_tensor_memset(p.grad,0,0,ggml_nbytes(p.grad));}
        Graph g(device);auto*joined=ggml_concat(g.ctx.p,block.params.at("part0").w,block.params.at("part1").w,dim);
        auto*loss=ggml_sum(g.ctx.p,ggml_sqr(g.ctx.p,joined));g.backward(loss,block);g.compute();
        double worst=0;index=0;for(auto&[key,p]:block.params){auto grads=read_tensor(p.grad);auto&v=values[index++];for(size_t i=0;i<v.size();++i)worst=std::max(worst,std::abs(double(grads[i])-2*double(v[i])));}
        need(worst<1e-6,"Concatenation ordinary adjoint mismatch");checks.push_back({{"axis",dim},{"maximum_absolute_gradient_error",worst}});
    }
    return {{"status","PASS"},{"scope","odd concatenation shapes, every axis; ordinary backward"},{"checks",checks}};
}
#include "qwen4_head_training.h"

static json native_training_capabilities(){
    return {{"schema",1},{"kind","pcc.native-training-capabilities.v1"},
        {"completed_update_budget",{{"schema",1},{"field","training_budget_seconds"},{"boundary","whole_update"},
            {"clock","steady_training_phase"},{"mode","full"},{"sequence_profile","dense-llama-short-v1"}}}};
}
static json train_model(const json&config){
    // The native child retains its own deadline if its Python owner disconnects.
    const int deadline=config.value("deadline_seconds",3600);
    need(deadline>=1&&deadline<=3600,"Native deadline must be 1..3600 seconds");
    alarm(unsigned(deadline));
    const bool timed=config.contains("training_budget_seconds");double training_limit=0;
    if(timed){
        need(config.at("training_budget_seconds").is_number(),"Numeric training phase budget required");
        training_limit=config.at("training_budget_seconds").get<double>();
        need(std::isfinite(training_limit)&&training_limit>0&&training_limit<deadline,"Training phase budget must be positive, finite and below the job deadline");
        need(!config.value("gradient_probe_only",false)&&!config.value("evaluate_only",false),"Training phase budget does not apply to forward/gradient-only probes");
    }

    need(config.value("backprop_mode",std::string("standard"))=="standard","This entry point requires ordinary end-to-end backpropagation");
    validate_rank_profile(config);
    const auto optimizer_config=OptimizerConfig::parse(config);
    if(optimizer_config.kind!="sgd"){
        need(config.value("optimizer_state_mode",std::string())=="fresh"||config.value("optimizer_state_mode",std::string())=="resume","Explicit fresh/resume optimizer state mode required");
        need(!config.value("gradient_probe_only",false)&&!config.value("evaluate_only",false),"Forward/gradient-only probes do not consume adaptive optimizer state; select SGD for those checks");
        need(native_file_sha256(config.at("model"))==config.at("base_sha256"),"Native adaptive training base SHA-256 mismatch");
    }
    auto names=config.at("devices").get<std::vector<std::string>>();need(!names.empty(),"Explicit devices required");
    for(auto&name:names)if(name!="CPU"){load_cuda();break;}
    const std::string mode=config.at("mode");need(mode=="full"||mode=="lora","Explicit full/lora mode required");
    GGUFSource source(config.at("model").get<std::string>());Chain model(source.geometry(),names,mode=="full",config.value("rank",4),config.value("block_devices",std::vector<int>{}));
    if(optimizer_config.kind!="sgd")need(model.h.llama_dense&&(mode=="full"||optimizer_config.kind=="adamw"||optimizer_config.factorwise_lora),"Adaptive route requires ordinary-Llama full training or explicit adaptive LoRA");
    const std::string sequence_profile=config.value("sequence_profile",std::string("short-v1"));
    if(timed)need(mode=="full"&&model.h.llama_dense&&sequence_profile=="dense-llama-short-v1","Training phase budget requires ordinary-Llama full standard backpropagation");
    const bool llama_profile=sequence_profile=="dense-llama-short-v1"||sequence_profile=="dense-llama-action-8k-v1"||sequence_profile=="dense-llama-action-selected-head-8k-v1"||sequence_profile=="dense-llama-action-recompute-8k-v1";
    need(sequence_profile=="short-v1"||sequence_profile=="tiny-cpu-long-v1"||sequence_profile=="dense-short-v1"||llama_profile,"Unknown sequence qualification profile");
    if(model.h.llama_dense)need(llama_profile,"Ordinary Llama requires its explicit bounded sequence profile");
    if(sequence_profile=="tiny-cpu-long-v1"){
        const auto&h=model.h;
        need(names==std::vector<std::string>{"CPU"}&&h.layers<=2&&h.hidden<=64&&h.ffn<=128&&h.vocab<=512&&h.heads<=2&&h.state<=8&&h.kernel<=4,
             "Long sequence profile is qualified only for bounded tiny CPU fixtures, not Wen");
        model.maximum_sequence=32768;model.efficient_sequence=true;
    }
    if(llama_profile){
        const auto&h=model.h;
        need(h.llama_dense&&h.layers<=42&&h.hidden<=4096&&h.ffn<=12288&&h.vocab<=262144&&h.heads<=32&&h.kvheads<=8&&h.head<=256,
             "Ordinary Llama bounded profile exceeds its inspected geometry bounds");
        model.maximum_sequence=sequence_profile=="dense-llama-short-v1"?512:8192;model.efficient_sequence=true;
        model.dense_action_graph=sequence_profile!="dense-llama-short-v1";
        model.recompute_attention=sequence_profile=="dense-llama-action-recompute-8k-v1";
        model.selected_loss_head=sequence_profile=="dense-llama-action-selected-head-8k-v1"||model.recompute_attention;
    }
    if(sequence_profile=="dense-short-v1"){
        need(!model.h.llama_dense,"Use the explicit ordinary Llama sequence profile");
        const auto&h=model.h;
        need(h.layers<=32&&h.hidden<=4096&&h.ffn<=12288&&h.vocab<=262144&&h.heads<=16&&h.kvheads<=4&&h.head<=256&&h.state<=128&&h.vheads<=32&&h.kheads<=16&&h.kernel<=4,
             "Dense short profile exceeds its inspected geometry bounds");
        model.maximum_sequence=512;model.efficient_sequence=true;
    }
    for(const auto&e:config.at("examples")){
        need(e.at("tokens").is_array()&&e.at("targets").is_array()&&e.at("loss_mask").is_array(),"Token arrays required");
        const size_t n=e.at("tokens").size();
        need(n>=2&&n<=size_t(model.maximum_sequence)&&e.at("targets").size()==n&&e.at("loss_mask").size()==n,"Sequence admission refused");
        if(model.efficient_sequence){
            need(n<=size_t(model.h.context),"Model context metadata is shorter than the training sequence");
            size_t selected=0;for(const auto&m:e.at("loss_mask")){need(m.is_boolean(),"Boolean loss mask required");if(m.get<bool>())++selected;}
            need(selected>0&&selected<=256,"Balanced sequence profiles support at most 256 selected target positions");
        }
    }
    const std::string memory_profile=config.value("memory_profile",std::string("conservative-v1"));
    need(memory_profile=="conservative-v1"||memory_profile=="allocator-v1","Unknown memory admission profile");
    const bool allocator=memory_profile=="allocator-v1";
    need(!allocator||sequence_profile=="dense-short-v1"||llama_profile,"Allocator admission is limited to bounded dense profiles");
    const bool admission_only=config.value("admission_only",false);
    auto plan=memory_plan(model,config,admission_only);std::cerr<<"MEMORY_ADMISSION "<<plan.dump()<<std::endl;
    auto finish=[&](json result){
        if(model.selected_loss_head){
            result["loss_projection"]=config.contains("logits_output")?"full-logits-diagnostic-v1":"selected-hidden-columns-v1";
            result["attention_profile"]=model.recompute_attention?"scaled-masked-softmax-rematerialized-v1":"scaled-masked-softmax-shared-mask-v1";
        }
        if(model.h.llama_dense){result["architecture_contract"]="llama-dense-v1";result["sequence_profile"]=sequence_profile;}
        if(allocator){
            result["memory_profile"]=memory_profile;result["allocation_peaks"]=json::array();
            for(auto&d:model.devices)result["allocation_peaks"].push_back({{"device",d->name},{"planned_graph_buffer_bytes",d->peak_planned_graph},{"checked_graphs",d->checked_graphs}});
        }
        return result;
    };
    if(admission_only){
        bool admitted=true;for(const auto&row:plan)admitted=admitted&&row.at("admitted").get<bool>();
        return finish({{"native",true},{"status",admitted?(allocator?"PERSISTENT_ADMISSION_PASS":"MEMORY_ADMISSION_PASS"):(allocator?"PERSISTENT_ADMISSION_REFUSED":"MEMORY_ADMISSION_REFUSED")},
            {"memory_plan",plan},{"model_layers",model.h.layers},{"weights_loaded",false},{"weights_updated",false},
            {"graph_allocation_qualified",false},{"promoted",false}});
    }
    source.load(model);
    if(config.contains("initial_adapter")){
        if(optimizer_config.kind!="sgd")need(config.contains("initial_adapter_sha256")&&native_file_sha256(config.at("initial_adapter"))==config.at("initial_adapter_sha256"),"Native adaptive parent adapter SHA-256 mismatch");
        source.load_adapter(model,config.at("initial_adapter"),config.at("base_sha256"));
    }
    auto examples=config.at("examples");need(examples.is_array()&&!examples.empty(),"Explicit training examples required");
    int batch=config.value("batch_size",1),steps=config.value("steps",1);float lr=config.value("learning_rate",.0001f);
    need(batch>0&&steps>0&&steps<=1000&&std::isfinite(lr)&&lr>0,"Invalid training budget");
    for(auto&e:examples)need(e.value("verified",false)&&e.contains("provenance_sha256"),"Verified owned training examples required");
    if(config.value("gradient_probe_only",false)){
        need(examples.size()==1,"Gradient probe admits one exact example");
        model.zero();const float loss=model.standard_sample(examples[0],true);
        auto gradients=model.gradients();int nonzero=0;for(const auto&row:gradients)nonzero+=row.at("l2").get<float>()>0;
        need(nonzero>0,"Gradient probe produced no nonzero parameter derivatives");
        return finish({{"native",true},{"status","GRADIENT_PROBE_PASS"},{"backprop_mode","standard"},{"mode",mode},
            {"loss",loss},{"gradients",gradients},{"memory_plan",plan},{"model_layers",model.h.layers},
            {"weights_updated",false},{"candidate_written",false},{"promoted",false}});
    }
    if(config.value("evaluate_only",false)){
        json losses=json::array();for(auto&e:examples){std::vector<float>logits;losses.push_back(model.standard_sample(e,false,1,config.contains("logits_output")?&logits:nullptr));
            if(config.contains("logits_output")){need(examples.size()==1,"One example per explicit logits artifact");auto path=config.at("logits_output").get<std::string>();int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);need(fd>=0,"Logits output already exists or is inaccessible");write_all(fd,logits.data(),logits.size()*4);need(::fsync(fd)==0,"Logits fsync failed");::close(fd);}}
        return finish({{"native",true},{"status","FORWARD_EXECUTED"},{"backprop_mode","standard"},{"losses",losses},{"memory_plan",plan},{"model_layers",model.h.layers},{"promoted",false}});
    }
    json reports=json::array();size_t cursor=config.value("example_cursor",size_t(0));
    std::unique_ptr<NativeOptimizer>optimizer;std::string dataset_hash;
    if(optimizer_config.kind!="sgd"){
        const std::string dataset=examples.dump();dataset_hash=native_digest_hex(reinterpret_cast<const unsigned char*>(dataset.data()),dataset.size());
        const std::string state_mode=config.at("optimizer_state_mode");
        need(config.contains("optimizer_state_output"),"Completed optimizer state output is required");
        const std::string state_output=config.at("optimizer_state_output");const std::string candidate=config.at("candidate");
        need(!std::filesystem::exists(state_output)&&!std::filesystem::exists(candidate),"Adaptive output artifact already exists");
        need(std::filesystem::absolute(state_output)!=std::filesystem::absolute(candidate)&&std::filesystem::absolute(state_output)!=std::filesystem::absolute(source.path),"Optimizer state must have its own output path");
        std::vector<Block*>parts;for(auto&b:model.blocks)parts.push_back(b.get());optimizer=std::make_unique<NativeOptimizer>(parts,optimizer_config);optimizer->allocate();
        if(state_mode=="resume"){
            need(config.contains("initial_optimizer_state")&&config.contains("initial_optimizer_state_sha256")&&config.contains("example_cursor"),"Complete pinned optimizer resume request required");
            if(mode=="lora")need(config.contains("initial_adapter")&&config.contains("initial_adapter_sha256"),"LoRA optimizer resume requires its exact parent adapter");
            load_optimizer_state(*optimizer,config.at("initial_optimizer_state"),config.at("initial_optimizer_state_sha256"),mode=="lora"?config.at("initial_adapter_sha256"):config.at("base_sha256"),dataset_hash,cursor);
        }else need(!config.contains("initial_optimizer_state")&&!config.contains("initial_optimizer_state_sha256")&&cursor==0,"Fresh optimizer state cannot silently reuse a cursor or supplied moments");
    }
    using TrainingClock=std::chrono::steady_clock;
    const auto phase_start=TrainingClock::now();double phase_seconds=0;
    for(int step=0;step<steps;++step){
        if(timed&&step>0&&phase_seconds>=training_limit)break;
        const auto step_start=TrainingClock::now();const double previous_boundary=phase_seconds;
        model.zero();int count=std::min(size_t(batch),examples.size()-(cursor%examples.size()));float before=0;
        for(int j=0;j<count;++j)before+=model.standard_sample(examples[(cursor+j)%examples.size()],true,1.f/count)/count;
        auto gradients=model.gradients();const auto gradient_end=TrainingClock::now();
        json optimizer_step;if(optimizer)optimizer_step=optimizer->step();else model.update(lr);const auto optimizer_end=TrainingClock::now();float after=0;
        for(int j=0;j<count;++j)after+=model.standard_sample(examples[(cursor+j)%examples.size()],false)/count;
        const auto evaluation_end=TrainingClock::now();
        cursor+=count;reports.push_back({{"step",step},{"before",before},{"after",after},{"examples",count},{"example_cursor",cursor},{"gradients",gradients}});
        if(optimizer)reports.back()["optimizer_step"]=optimizer_step;
        std::cerr<<"NATIVE_STANDARD_STEP "<<step<<" "<<before<<" "<<after<<std::endl;
        phase_seconds=std::chrono::duration<double>(TrainingClock::now()-phase_start).count();
        if(timed||config.value("record_timing",false))reports.back()["timing"]={{"seconds",phase_seconds-previous_boundary},
            {"gradient_and_coverage_seconds",std::chrono::duration<double>(gradient_end-step_start).count()},
            {"optimizer_seconds",std::chrono::duration<double>(optimizer_end-gradient_end).count()},
            {"post_update_evaluation_seconds",std::chrono::duration<double>(evaluation_end-optimizer_end).count()}};
    }
    auto output=config.at("candidate").get<std::string>();need(std::filesystem::absolute(output)!=std::filesystem::absolute(source.path),"Base overwrite forbidden");save_candidate(model,source,output,config.at("base_sha256"));
    json result={{"status","MECHANICS_EXECUTED"},{"native",true},{"backprop_mode","standard"},{"mode",mode},{"optimizer",optimizer_config.kind},{"model_layers",model.h.layers},{"memory_plan",plan},{"steps",reports},{"candidate",output},{"example_cursor",cursor},{"promoted",false},{"save_reload_qualified",false}};
    if(timed)result["training_budget"]={{"schema",1},{"requested_seconds",training_limit},{"elapsed_seconds",phase_seconds},
        {"overrun_seconds",std::max(0.,phase_seconds-training_limit)},{"remaining_seconds",std::max(0.,training_limit-phase_seconds)},
        {"completed_updates",reports.size()},{"step_cap",steps},{"stop_reason",reports.size()==size_t(steps)?"step_cap":"training_budget"},
        {"boundary","whole_update"},{"clock","steady_training_phase"}};
    if(optimizer){
        const std::string state_path=config.at("optimizer_state_output");const auto candidate_hash=native_file_sha256(output);
        const auto state_hash=save_optimizer_state(*optimizer,state_path,candidate_hash,dataset_hash,cursor);
        result["optimizer_checkpoint"]={{"path",state_path},{"sha256",state_hash},{"candidate_sha256",candidate_hash},{"dataset_sha256",dataset_hash},{"completed_steps",optimizer->completed_steps},{"example_cursor",cursor},{"config",optimizer_config.canonical()},{"groups",optimizer->groups()},{"state_bytes",optimizer->state_bytes()},{"scope","completed update; not mid-step transactional recovery"}};
    }
    return finish(result);
}
int main(int argc,char**argv){try{
    setenv("GGML_NO_BACKTRACE","1",1);
    ggml_set_abort_callback([](const char*message){std::cerr<<"NATIVE_ABORT "<<message<<std::endl;void*frames[32];int n=backtrace(frames,32);backtrace_symbols_fd(frames,n,2);});
    if(argc==2&&std::string(argv[1])=="--capabilities"){std::cout<<native_training_capabilities().dump(2)<<std::endl;return 0;}
    if(argc==3&&std::string(argv[1])=="--merge-adapter"){std::ifstream in(argv[2]);need(bool(in),"Cannot read merge request");json request;in>>request;std::cout<<merge_adapter_model(request).dump(2)<<std::endl;return 0;}
    if(argc==3&&std::string(argv[1])=="--optimizer-diagnostic"){std::ifstream in(argv[2]);need(bool(in),"Cannot read optimizer diagnostic request");json request;in>>request;std::cout<<optimizer_diagnostic(request).dump(2)<<std::endl;return 0;}
    if(argc==3&&std::string(argv[1])=="--inspect"){std::cout<<inspect_model(argv[2]).dump(2)<<std::endl;return 0;}
    if(argc==3&&(std::string(argv[1])=="--train"||std::string(argv[1])=="--admit-training"||std::string(argv[1])=="--probe-gradients")){
        std::ifstream in(argv[2]);need(bool(in),"Cannot read private training request");json config;in>>config;
        if(std::string(argv[1])=="--admit-training")config["admission_only"]=true;
        if(std::string(argv[1])=="--probe-gradients")config["gradient_probe_only"]=true;
        const bool qwen4=config.value("sequence_profile",std::string())=="qwen4-bf16-head-lora-v1";
        std::cout<<(qwen4?qwen4_head_train(config):train_model(config)).dump(2)<<std::endl;return 0;
    }
    if(argc==3&&std::string(argv[1])=="--concat-test"){if(std::string(argv[2])!="CPU")load_cuda();std::cout<<concat_test(argv[2]).dump(2)<<std::endl;return 0;}
    if(argc==3&&(std::string(argv[1])=="--gradient-diagnostic"||std::string(argv[1])=="--llama-gradient-diagnostic")){
        if(std::string(argv[2])!="CPU")load_cuda();auto report=self_test(argv[2],true,std::string(argv[1])=="--llama-gradient-diagnostic");std::cout<<report.dump(2)<<std::endl;return report.at("status")=="PASS"?0:3;
    }
    if(argc==3&&(std::string(argv[1])=="--chain-test"||std::string(argv[1])=="--chain-test-efficient"||std::string(argv[1])=="--llama-chain-test"||std::string(argv[1])=="--llama-chain-diagnostic")){
        std::vector<std::string>names;std::string value=argv[2];size_t begin=0,end;
        while((end=value.find(',',begin))!=std::string::npos){names.push_back(value.substr(begin,end-begin));begin=end+1;}names.push_back(value.substr(begin));
        for(auto&name:names)if(name!="CPU"){load_cuda();break;}
        const bool llama=std::string(argv[1]).rfind("--llama-chain-",0)==0;
        std::cout<<chain_test(names,std::string(argv[1])=="--chain-test-efficient"||llama,llama,std::string(argv[1])=="--llama-chain-diagnostic").dump(2)<<std::endl;return 0;
    }
    need(argc==3&&std::string(argv[1])=="--self-test","Usage: pcc-native-train --self-test CPU|CUDA0");
    if(std::string(argv[2])!="CPU")load_cuda();
    std::cout<<self_test(argv[2]).dump(2)<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<"PCC NATIVE TRAINING: "<<e.what()<<std::endl;return 2;}}
