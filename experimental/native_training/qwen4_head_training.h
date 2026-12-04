// The frozen Qwen4 worker supplies its output-head input and full base logits.
// Only the two F32 factors take part in the differentiable native graph.
#pragma once

static constexpr int qwen4_head_width=2048, qwen4_head_vocab=248320, qwen4_head_rank=8;

static std::vector<float> qwen4_head_values(const json&record, size_t count){
    const auto hash=record.at("sha256").get<std::string>();
    need(native_digest_valid(hash),"Pinned Qwen4 feature SHA-256 required");
    std::ifstream input(record.at("path").get<std::string>(),std::ios::binary);
    std::vector<float> values(count);
    const auto bytes=count*sizeof(float);
    input.read(reinterpret_cast<char*>(values.data()),bytes);
    need(bool(input)&&input.peek()==std::char_traits<char>::eof(),"Invalid Qwen4 feature extent");
    need(native_digest_hex(reinterpret_cast<const unsigned char*>(values.data()),bytes)==hash,
         "Qwen4 feature SHA-256 mismatch");
    need(std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);}),"Nonfinite Qwen4 feature");
    return values;
}

static float qwen4_head_loss(Block&block,const std::vector<float>&hidden,const std::vector<float>&base,int target,bool backward){
    Graph graph(std::vector<Device*>{&block.device},4096,true);
    auto* context=graph.ctx.p;
    auto& factors=block.params.at("output.weight");
    auto* inner=optimizer_mm(graph,factors.a,graph.input(qwen4_head_width,1,hidden));
    auto* update=optimizer_mm(graph,factors.b,inner);
    auto* logits=ggml_add(context,graph.input(qwen4_head_vocab,1,base),update);
    std::vector<float> labels(qwen4_head_vocab);
    labels.at(target)=1;
    auto* loss=ggml_cross_entropy_loss(context,logits,graph.input(qwen4_head_vocab,1,labels));
    if(backward)graph.backward(loss,block);else graph.forward(loss);
    graph.compute();
    float value=read_tensor(loss).at(0);
    need(std::isfinite(value),"Nonfinite Qwen4 head loss");
    return value;
}

static void qwen4_save_head_lora(Block&block,const std::string&destination,const std::string&base){
    Context metadata(1<<20);
    std::unique_ptr<gguf_context,decltype(&gguf_free)> gguf(gguf_init_empty(),gguf_free);
    need(bool(gguf),"Cannot create GGUF adapter metadata");
    gguf_set_val_str(gguf.get(),"general.architecture","qwen4_moe");
    gguf_set_val_str(gguf.get(),"general.type","adapter");
    gguf_set_val_str(gguf.get(),"adapter.type","lora");
    gguf_set_val_f32(gguf.get(),"adapter.lora.alpha",qwen4_head_rank);
    gguf_set_val_str(gguf.get(),"pcc.training.base_sha256",base.c_str());
    auto& factors=block.params.at("output.weight");
    std::array<T*,2> parameters{factors.a,factors.b};
    for(auto*weight:parameters){
        auto*desc=ggml_dup_tensor(metadata.p,weight);
        ggml_set_name(desc,weight->name);
        gguf_add_tensor(gguf.get(),desc);
    }
    const int fd=::open(destination.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
    need(fd>=0,"Cannot create immutable Qwen4 adapter");
    try{
        const auto length=gguf_get_meta_size(gguf.get());
        std::vector<char> header(length);
        gguf_get_meta_data(gguf.get(),header.data());
        write_all(fd,header.data(),header.size());
        size_t position=0;
        for(size_t i=0;i<parameters.size();++i){
            const auto offset=gguf_get_tensor_offset(gguf.get(),i);
            need(offset>=position,"Overlapping Qwen4 adapter tensor layout");
            if(offset>position){
                std::vector<char> pad(offset-position);
                write_all(fd,pad.data(),pad.size());
            }
            auto values=read_tensor(parameters[i]);
            need(std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);}),"Nonfinite Qwen4 adapter");
            const auto bytes=values.size()*sizeof(float);
            write_all(fd,values.data(),bytes);position=offset+bytes;
        }
        need(::fsync(fd)==0,"Qwen4 candidate fsync failed");
    }catch(...){::close(fd);throw;}
    ::close(fd);
}

static json qwen4_head_train(const json&config){
    optimizer_little_endian();
    const int deadline=config.value("deadline_seconds",60);
    need(deadline>=1&&deadline<=3600,"Bounded Qwen4 training deadline required");
    alarm(unsigned(deadline));
    const auto recipe=OptimizerConfig::parse(config);
    const auto base=config.at("base_sha256").get<std::string>();
    const auto steps=config.at("steps").get<int>();
    const auto budget=config.at("host_budget_bytes").get<size_t>();
    const auto state_mode=config.at("optimizer_state_mode").get<std::string>();
    const auto& examples=config.at("examples");
    need(!config.value("gradient_probe_only",false)&&!config.value("evaluate_only",false),
         "Qwen4 training accepts completed updates or admission inspection");
    need(config.at("mode")=="lora"&&config.at("rank").is_number_integer()&&config.at("rank")==qwen4_head_rank
         &&config.at("target")=="output.weight"&&config.at("steps").is_number_integer()
         &&config.at("host_budget_bytes").is_number_unsigned()
         &&config.at("source_precision")=="bf16"&&recipe.kind=="adamw"&&!recipe.factorwise_lora
         &&native_digest_valid(base)&&steps>=1&&steps<=16&&examples.is_array()&&examples.size()>=1&&examples.size()<=8,
         "Expected the bounded Qwen4 BF16 output-head LoRA profile");
    need(state_mode=="fresh"||state_mode=="resume","Qwen4 optimizer mode must be fresh or resumed");
    constexpr size_t reserve=64ull<<20;
    const size_t fixed=4ull*qwen4_head_rank*(qwen4_head_width+qwen4_head_vocab)*sizeof(float)+reserve;
    if(config.value("admission_only",false))
        return {{"status","ADMISSION_CHECKED"},{"admitted",fixed<=budget&&fixed<=Device::host_available()},
                {"minimum_host_budget_bytes",fixed},{"host_budget_bytes",budget}};
    need(fixed<=budget&&fixed<=Device::host_available(),"Qwen4 head training memory admission refused");
    Device device("CPU");
    device.allocation_guard=true;
    device.fixed_bytes=fixed-reserve;device.reserve_bytes=reserve;device.budget_bytes=budget;
    device.host_reserve_bytes=reserve;
    Block block(device,false,qwen4_head_rank);
    block.add_adapter("output.weight",qwen4_head_width,qwen4_head_vocab);
    block.allocate();block.initialize_adapters();
    NativeOptimizer optimizer({&block},recipe);
    optimizer.allocate();
    json data_id={{"base",base},{"features",json::array()}};
    for(const auto&example:examples){
        const auto tokens=example.at("tokens").get<std::vector<int>>();
        const int target=example.at("target");
        need(!tokens.empty()&&tokens.size()<=128&&target>=0&&target<qwen4_head_vocab&&
             std::all_of(tokens.begin(),tokens.end(),[](int token){return token>=0&&token<qwen4_head_vocab;}),
             "Invalid Qwen4 training token extent");
        data_id["features"].push_back({{"tokens",tokens},{"target",target},
            {"hidden_sha256",example.at("hidden").at("sha256")},{"logits_sha256",example.at("logits").at("sha256")}});
    }
    const auto manifest=data_id.dump();
    const auto dataset_hash=native_digest_hex(reinterpret_cast<const unsigned char*>(manifest.data()),manifest.size());
    uint64_t cursor=config.value("example_cursor",uint64_t(0));
    if(state_mode=="resume"){
        const auto parent=config.at("initial_adapter").get<std::string>();
        const auto parent_hash=config.at("initial_adapter_sha256").get<std::string>();
        need(native_digest_valid(parent_hash)&&native_file_sha256(parent)==parent_hash,"Qwen4 parent adapter SHA-256 mismatch");
        GGUFSource source(parent);
        const auto binding=gguf_find_key(source.file,"pcc.training.base_sha256");
        const auto alpha=gguf_find_key(source.file,"adapter.lora.alpha");
        need(binding>=0&&gguf_get_kv_type(source.file,binding)==GGUF_TYPE_STRING&&base==gguf_get_val_str(source.file,binding)
             &&alpha>=0&&gguf_get_kv_type(source.file,alpha)==GGUF_TYPE_FLOAT32&&gguf_get_val_f32(source.file,alpha)==qwen4_head_rank
             &&gguf_get_n_tensors(source.file)==2,"Qwen4 parent adapter identity differs");
        for(auto[weight,gradient]:block.trainable()){
            const auto index=gguf_find_tensor(source.file,weight->name);
            need(index>=0&&gguf_get_tensor_type(source.file,index)==GGML_TYPE_F32,"Missing Qwen4 parent factor");
            const auto* dims=gguf_get_tensor_ne(source.file,index);
            need(dims[0]==weight->ne[0]&&dims[1]==weight->ne[1]&&dims[2]==1&&dims[3]==1,
                 "Qwen4 parent factor shape differs");
            put(weight,source.values(weight->name));
        }
        load_optimizer_state(optimizer,config.at("initial_optimizer_state"),config.at("initial_optimizer_state_sha256"),
                             parent_hash,dataset_hash,cursor);
        need(cursor==optimizer.completed_steps,"Qwen4 single-example cursor differs from the optimizer step");
    }else{
        for(const auto*key:{"initial_adapter","initial_adapter_sha256","initial_optimizer_state","initial_optimizer_state_sha256"})
            need(!config.contains(key),"Fresh Qwen4 training cannot use a parent artifact");
        need(cursor==0,"Fresh Qwen4 training requires cursor zero");
    }
    json reports=json::array();
    for(int step=0;step<steps;++step){
        const auto& example=examples.at(cursor%examples.size());
        auto hidden=qwen4_head_values(example.at("hidden"),qwen4_head_width);
        auto logits=qwen4_head_values(example.at("logits"),qwen4_head_vocab);
        const int target=example.at("target");
        block.zero();
        const auto before=qwen4_head_loss(block,hidden,logits,target,true);
        json gradients=json::array();
        bool nonzero=false;
        for(auto[weight,gradient]:block.trainable()){
            auto values=read_tensor(gradient);
            double square=0;
            for(auto value:values){need(std::isfinite(value),"Nonfinite Qwen4 factor gradient");square+=double(value)*value;}
            nonzero|=square>0;
            gradients.push_back({{"tensor",weight->name},{"l2",std::sqrt(square)},
                {"sha256",native_digest_hex(reinterpret_cast<const unsigned char*>(values.data()),values.size()*sizeof(float))}});
        }
        need(nonzero,"Qwen4 output-head gradient is zero");
        const auto update=optimizer.step();
        const auto after=qwen4_head_loss(block,hidden,logits,target,false);
        reports.push_back({{"before",before},{"after",after},{"gradients",std::move(gradients)},
                           {"optimizer_step",update},{"example_cursor",++cursor}});
    }
    const auto output=std::filesystem::absolute(config.at("output_directory").get<std::string>());
    need(::mkdir(output.c_str(),0700)==0,"Qwen4 job output directory must be fresh");
    const auto candidate=output/"adapter.gguf", state=output/"optimizer.state";
    std::string candidate_hash,state_hash;
    try{
        qwen4_save_head_lora(block,candidate.string(),base);
        candidate_hash=native_file_sha256(candidate.string());
        state_hash=save_optimizer_state(optimizer,state.string(),candidate_hash,dataset_hash,cursor);
    }catch(...){
        std::error_code error;
        std::filesystem::remove(candidate,error);std::filesystem::remove(state,error);std::filesystem::remove(output,error);
        throw;
    }
    return {{"status","MECHANICS_EXECUTED"},{"native",true},{"mode","lora"},{"target","output.weight"},
            {"rank",qwen4_head_rank},{"trainable_parameters",qwen4_head_rank*(qwen4_head_width+qwen4_head_vocab)},
            {"source_precision","bf16"},{"frozen_base_sha256",base},{"host_budget_bytes",budget},
            {"peak_planned_graph_bytes",device.peak_planned_graph},{"optimizer","adamw"},
            {"candidate",candidate.string()},{"example_cursor",cursor},{"steps",reports},{"promoted",false},
            {"optimizer_checkpoint",{{"path",state.string()},{"sha256",state_hash},{"candidate_sha256",candidate_hash},
                {"dataset_sha256",dataset_hash},{"completed_steps",optimizer.completed_steps},{"example_cursor",cursor},
                {"config",recipe.canonical()},{"groups",optimizer.groups()},{"state_bytes",optimizer.state_bytes()}}}};
}
