"""Read the local split Qwen2.5 7B Q4_K_M checkpoint, one decoder block at a time."""
import struct,math
import torch
import torch.nn.functional as F
from make_data import DIR,TARGET
DEVICE="cuda"
DTYPE=torch.float16
INTERN=TARGET=="intern"
WIDTH=4096 if INTERN else 3584
LAYERS=32 if INTERN else 28
EPS=1e-5 if INTERN else 1e-6

def catalog():
    index={}
    for path in sorted(DIR.glob("*.gguf")):
        with path.open("rb") as f:
            def number(fmt):return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
            def value(t):
                if t==8:return f.read(number("Q")).decode()
                if t==9:
                    ty=number("I")
                    for _ in range(number("Q")):value(ty)
                    return None
                return number("BbHhIif?xxQqd"[t])
            assert f.read(4)==b"GGUF" and number("I")==3
            nt,nk=number("Q"),number("Q")
            meta={}
            for _ in range(nk):
                name=value(8)
                meta[name]=value(number("I"))
            if meta.get("split.no",0)==0:
                arch="internlm2" if INTERN else "qwen2"
                for key,expected in {"block_count":LAYERS,"embedding_length":WIDTH,"attention.head_count":WIDTH//128,
                    "attention.head_count_kv":8 if INTERN else 4,"rope.freq_base":1e6}.items():assert meta[arch+"."+key]==expected
                assert math.isclose(meta[arch+".attention.layer_norm_rms_epsilon"],EPS,rel_tol=1e-5)
            entries=[]
            for _ in range(nt):
                name=value(8)
                shape=tuple(number("Q") for _ in range(number("I")))[::-1]
                entries.append((name,shape,number("I"),number("Q")))
            align=meta.get("general.alignment",32)
            base=(f.tell()+align-1)//align*align
            for name,shape,t,offset in entries:
                assert name not in index
                index[name]=(path,shape,t,base+offset)
    assert len(index)==(291 if INTERN else 339)
    return index

def dequant(raw,t):
    # GGML K-quants have 256 values per super-block.
    if t==12:
        x=raw.view(-1,144)
        d=x[:,:4].contiguous().view(torch.float16).float()
        a,b,c=x[:,4:16].split(4,dim=1)
        sc=torch.cat([a&63,(c&15)|((a>>6)<<4)],1).float()*d[:,:1]
        mn=torch.cat([b&63,(c>>4)|((b>>6)<<4)],1).float()*d[:,1:]
        q=x[:,16:].reshape(-1,4,32)
        v=torch.stack((q&15,q>>4),2).reshape(-1,8,32)
        return (v*sc[:,:,None]-mn[:,:,None]).to(DTYPE)
    assert t==14
    x=raw.view(-1,210)
    d=x[:,208:].contiguous().view(torch.float16).float()
    scales=x[:,192:208].view(torch.int8).float()*d
    lo=x[:,:128].reshape(-1,2,2,32)
    hi=x[:,128:192].reshape(-1,2,32)
    a=torch.cat((lo&15,lo>>4),2)
    b=torch.stack([((hi>>i)&3)<<4 for i in (0,2,4,6)],2)
    q=(a|b).reshape(-1,16,16).float()-32
    return (q*scales[:,:,None]).to(DTYPE)

class Weights:
    def __init__(self):
        self.index=catalog()
    def get(self,key):
        path,shape,t,offset=self.index[key]
        n=math.prod(shape)
        with path.open("rb") as f:
            f.seek(offset)
            if t==0:return torch.frombuffer(bytearray(f.read(4*n)),dtype=torch.float32).to(DEVICE).view(shape)
            assert n%256==0
            block={12:144,14:210}[t]
            out=torch.empty((n//256,256),device=DEVICE,dtype=DTYPE)
            for start in range(0,len(out),65536):
                count=min(65536,len(out)-start)
                raw=torch.frombuffer(bytearray(f.read(count*block)),dtype=torch.uint8).to(DEVICE)
                out[start:start+count].copy_(dequant(raw,t).view(count,256))
            return out.view(shape)
    def layer(self,i):
        prefix=f"blk.{i}."
        return {k[len(prefix):]:self.get(k) for k in self.index if k.startswith(prefix)}

def rms(x,scale):
    z=x.float()
    return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+EPS)*scale).to(DTYPE)

def rope_tables(n):
    freq=1e6**(-torch.arange(0,128,2,device=DEVICE).float()/128)
    angles=torch.outer(torch.arange(n,device=DEVICE).float(),freq)
    return angles.cos(),angles.sin()

def attention_block(x,w,angles,adapt=None):
    def project(h,name):
        a=F.linear(h,w[name+".weight"])
        if name+".bias" in w:a=(a.float()+w[name+".bias"]).to(DTYPE)
        if adapt is not None and name in adapt:
            u,v,scale=adapt[name]
            a=a+(F.linear(F.linear(h,u.to(DTYPE)),v.to(DTYPE))*scale)
        return a
    b,n,_=x.shape
    cos,sin=angles
    def rotary(v):
        if INTERN:
            u,t=v.float().reshape(b,v.shape[1],n,64,2).unbind(-1)
            return torch.stack((u*cos-t*sin,u*sin+t*cos),-1).flatten(-2).to(DTYPE)
        u,t=v.float().chunk(2,-1)
        return torch.cat([u*cos-t*sin,u*sin+t*cos],-1).to(DTYPE)
    h=rms(x,w["attn_norm.weight"])
    def heads(name):return project(h,"attn_"+name).view(b,n,-1,128).transpose(1,2)
    q,k,v=rotary(heads("q")),rotary(heads("k")),heads("v")
    repeats=q.shape[1]//k.shape[1]
    z=F.scaled_dot_product_attention(q,k.repeat_interleave(repeats,1),v.repeat_interleave(repeats,1),is_causal=True)
    x=x+project(z.transpose(1,2).reshape(b,n,WIDTH),"attn_output").float()
    h=rms(x,w["ffn_norm.weight"])
    return x+project(F.silu(project(h,"ffn_gate"))*project(h,"ffn_up"),"ffn_down").float()
