import torch, tile, reconstruction as ref, statistics,json
from safetensors import safe_open
torch.manual_seed(240)
def pack(x,t):
    return x.reshape(len(x),-1,t).transpose(0,1).contiguous().reshape_as(x)
def panel(src):
    groups={}
    for name,scale in ref.names(src.keys()).items():
        c=src.get_tensor(name).cuda()
        s=src.get_tensor(scale).cuda()
        key=tuple(c.shape)
        if key not in ref.TILES:continue
        x=torch.randn(4,c.shape[1],device='cuda',dtype=torch.bfloat16)
        a=ref.Projection(c,s)
        b=tile.Projection(pack(c,64),pack(s,2))
        for size in (1,2,3,4):
            assert torch.equal(a(x[:size]),b(x[:size]))
        groups.setdefault(key,[]).append((x,a,b))
    torch.cuda.synchronize()
    out=[]
    for key,items in groups.items():
        graphs=[]
        for mode in (1,2):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for item in items: item[mode](item[0])
            for i in range(10):g.replay()
            graphs.append(g)
        times=[[],[]]
        for trial in range(8):
            for j in (trial%2,1-trial%2):
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for i in range(60):graphs[j].replay()
                b.record()
                b.synchronize()
                times[j].append(a.elapsed_time(b)*1000/60/len(items))
        print(key,len(items),*[round(statistics.median(t),3) for t in times])
        out.append(dict(shape=key,count=len(items),us=times))
    assert set(groups)==set(ref.TILES)
    json.dump(out,open('results.json','x'))
with safe_open(ref.location(),framework="pt",device="cpu") as src:panel(src)
