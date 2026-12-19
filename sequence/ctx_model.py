"""Same learned attention pooling; factorial adaptation and local-span modules."""
from ctx_common import *
import torch
from torch import nn
from torch.nn import functional as F
from transformers import EsmModel

class LoRA(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base;self.a=nn.Linear(1280,8,bias=False);self.b=nn.Linear(8,1280,bias=False)
        nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5));nn.init.zeros_(self.b.weight);self.drop=nn.Dropout(.05)
    def forward(self,x):return self.base(x)+self.b(self.a(self.drop(x)))*2

def convolution(x,weight,bias,dilation,backend):
    if backend=='native':return F.conv1d(x.transpose(1,2),weight,bias,padding=dilation,dilation=dilation).transpose(1,2)
    assert backend=='gemm'
    length=x.shape[1];padded=F.pad(x,(0,0,dilation,dilation))
    patches=torch.stack([padded[:,i*dilation:i*dilation+length,:] for i in range(3)],dim=-1)
    return F.linear(patches.flatten(2),weight.flatten(1),bias)

class LocalBlock(nn.Module):
    def __init__(self,index,variant,backend):
        super().__init__();self.index=index;self.variant=variant;self.backend=backend
        self.norm=nn.LayerNorm(128,eps=1e-5);self.conv=nn.Conv1d(128,128,3,padding=1);self.drop=nn.Dropout(.1)
    def forward(self,x,mask):
        y=self.norm(x)*mask
        if self.variant=='C1':
            parts=[];start=0
            for width,dilation in [(43,1),(43,2),(42,3)]:
                parts.append(convolution(y,self.conv.weight[start:start+width],self.conv.bias[start:start+width],dilation,self.backend));start+=width
            y=torch.cat(parts,dim=-1)
        else:y=convolution(y,self.conv.weight,self.conv.bias,[1,2][self.index] if self.variant=='C0' else 3,self.backend)
        return (x+self.drop(F.gelu(y)))*mask

class Head(nn.Module):
    def __init__(self,variant,backend):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(1280,eps=1e-5),nn.Linear(1280,128),nn.GELU(),nn.Dropout(.1))
        self.blocks=nn.ModuleList([LocalBlock(i,variant,backend) for i in range(2)])
        self.norm=nn.LayerNorm(128,eps=1e-5)
        self.score=nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1,bias=False))
        self.classifier=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,h,mask,core_mask=None):
        pooling_mask=mask if core_mask is None else (mask & core_mask)
        assert pooling_mask.any(1).all()
        m=mask[:,:,None].to(h.dtype);x=self.project(h)*m
        for block in self.blocks:x=block(x,m)
        u=self.norm(x);e=self.score(u).squeeze(-1).float().masked_fill(~pooling_mask,float('-inf'))
        w=torch.softmax(e,dim=1);return self.classifier((u*w[:,:,None]).sum(1)).squeeze(-1)

class Network(nn.Module):
    def __init__(self,adaptation='F',variant='C0',backend='gemm'):
        super().__init__();self.adaptation=adaptation
        # Allocate the common task head before adaptation-specific random draws.
        self.head=Head(variant,backend)
        base=EsmModel.from_pretrained(model_path(),local_files_only=True,add_pooling_layer=False)
        assert len(base.encoder.layer)==33 and base.config.hidden_size==1280
        assert base.config.hidden_dropout_prob==base.config.attention_probs_dropout_prob==0
        base.requires_grad_(False)
        self.blocks=nn.ModuleList(list(base.encoder.layer)[25:]);self.post_norm=base.encoder.emb_layer_norm_after
        del base
        if adaptation=='L':
            for block in self.blocks:
                block.attention.self.query=LoRA(block.attention.self.query)
                block.attention.self.value=LoRA(block.attention.self.value)
        else:
            assert adaptation=='F';self.blocks.requires_grad_(True)
        self.post_norm.requires_grad_(False)
        count=sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert count=={'L':610177,'F':157702017}[adaptation],('PARAMETER_COUNT',count)
        assert sum(p.numel() for p in self.head.parameters())==282497
    def residue_features(self,prefix,attention):
        h=prefix
        extended=(1-attention[:,None,None,:].to(h.dtype))*torch.finfo(h.dtype).min
        for block in self.blocks:h=block(h,attention_mask=extended)[0]
        return self.post_norm(h)[:,1:-1]
    def forward(self,prefix,attention,valid_mask,core_mask):return self.head(self.residue_features(prefix,attention),valid_mask,core_mask)
    def trainable_state(self):return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}
    def load_trainable(self,state):
        expected={n for n,p in self.named_parameters() if p.requires_grad};assert set(state)==expected
        result=self.load_state_dict(state,strict=False);assert not result.unexpected_keys

def optimizer(net,adapt_lr):
    if getattr(net,'adaptation',None)=='N': return torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=adapt_lr,weight_decay=.01,foreach=False)
    return torch.optim.AdamW([
        {'params':[p for n,p in net.named_parameters() if p.requires_grad and n.startswith('head.')],'lr':1e-4,'initial_lr':1e-4},
        {'params':[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('head.')],'lr':adapt_lr,'initial_lr':adapt_lr}],
        weight_decay=.01,foreach=False)

def rng_state():return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(),'numpy':np.random.get_state(),'python':random.getstate()}
def restore_rng(s):
    torch.set_rng_state(s['torch']);torch.cuda.set_rng_state(s['cuda']);np.random.set_state(s['numpy']);random.setstate(s['python'])
def equal(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def checkpoint(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save(payload,tmp);tmp.replace(path);save(path.with_suffix('.hash.json'),{'sha256':sha(path),'step':payload['step']})
def load_checkpoint(path):
    path=Path(path);assert sha(path)==read(path.with_suffix('.hash.json'))['sha256'];return torch.load(path,map_location='cpu',weights_only=False)

