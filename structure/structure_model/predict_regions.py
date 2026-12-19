"""Offline frozen SaProt-650M region classifier. No training or network access."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'2')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import torch

class RegionHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=torch.nn.Sequential(torch.nn.Linear(1280,128),torch.nn.Tanh(),torch.nn.Linear(128,1))
        self.classify=torch.nn.Sequential(torch.nn.LayerNorm(2561),torch.nn.Linear(2561,256),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(256,1))
    def forward(self,x,mask):
        x=x.float();n=mask.sum(1,keepdim=True)
        w=self.attn(x).squeeze(-1).masked_fill(~mask,-torch.inf).softmax(1)
        att=(x*w[:,:,None]).sum(1);mean=(x*mask[:,:,None]).sum(1)/n
        return self.classify(torch.cat([att,mean,n.float().log1p()/4],dim=1)).squeeze(-1)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def load_heads(folder):
    if sha(folder/'model_config.json')!='f23fd4f057f0834c91723df1b2723aa97ebf1b66a3e28722bc2c3a0eddbaf4c4':raise ValueError('Unexpected model configuration')
    config=json.loads((folder/'model_config.json').read_text(encoding='utf8'));heads=[]
    for r in config['heads']:
        p=folder/r['file']
        if sha(p)!=r['sha256']:raise ValueError('Head hash mismatch')
        d=torch.load(p,map_location='cpu');m=RegionHead();m.load_state_dict(d['model'],strict=True)
        m.requires_grad_(False);m.eval();heads.append(m)
    assert len(heads)==3
    return config,heads

@torch.inference_mode()
def predict(x,lengths,heads,batch=512):
    assert x.ndim==3 and x.shape[2]==1280 and x.shape[0]==len(lengths)
    assert len(x)>0 and np.isfinite(x).all()
    lengths=np.asarray(lengths,dtype=int)
    if not np.all((lengths>=5)&(lengths<=23)&(lengths<=x.shape[1])):
        raise ValueError('This snapshot was evaluated on 5–23 residue regions; unsupported effective length.')
    mask=np.arange(x.shape[1])[None,:]<lengths[:,None];allp=[]
    for model in heads:
        out=[]
        for start in range(0,len(x),batch):
            xx=torch.from_numpy(np.array(x[start:start+batch],copy=True));mm=torch.from_numpy(mask[start:start+batch])
            out.append(model(xx,mm).sigmoid().float().numpy())
        allp.append(np.concatenate(out))
    members=np.stack(allp,axis=1)
    return members,members.mean(axis=1)

@torch.inference_mode()
def encode_chain(tokens,asset):
    """CPU float32 encoder; FP16 chain-cache boundary, same window positions as training.

    Historical performance was measured with BF16 GPU encoding. CPU float32 encoding
    may differ numerically; the reproducibility acceptance targets archived embeddings.
    """
    from transformers import EsmForMaskedLM,EsmTokenizer
    tok=EsmTokenizer.from_pretrained(str(asset),local_files_only=True)
    wrap=EsmForMaskedLM.from_pretrained(str(asset),local_files_only=True)
    model=wrap.esm;del wrap;model.requires_grad_(False);model.eval()
    n=len(tokens);assert n>0;window=1022;stride=768
    starts=list(range(0,max(1,n-window+1),stride))
    if starts[-1]+window<n:starts.append(max(0,n-window))
    acc=np.zeros((n,1280),np.float32);counts=np.zeros(n,np.int32)
    for st in sorted(set(starts)):
        ids=tok.convert_tokens_to_ids(tokens[st:st+window])
        if tok.unk_token_id in ids:raise ValueError('Unknown AA+3Di combined token')
        inp=torch.tensor([[tok.cls_token_id]+ids+[tok.eos_token_id]])
        a=model(input_ids=inp,attention_mask=torch.ones_like(inp),return_dict=True).last_hidden_state[0,1:-1].float().numpy()
        assert np.isfinite(a).all();acc[st:st+len(ids)]+=a;counts[st:st+len(ids)]+=1
    assert np.all(counts>0)
    return (acc/counts[:,None]).astype(np.float16)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,default=Path(__file__).resolve().parent)
    g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--embeddings',type=Path);g.add_argument('--chains',type=Path)
    ap.add_argument('--regions',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--backbone',type=Path);ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args();assert 1<=args.threads<=4;torch.set_num_threads(args.threads)
    config,heads=load_heads(args.model)
    with args.regions.open(encoding='utf-8-sig',newline='') as f:regions=list(csv.DictReader(f,delimiter='\t'))
    assert len({r['id'] for r in regions})==len(regions),'Duplicate region ids'
    if args.embeddings:
        x=np.load(args.embeddings,allow_pickle=False,mmap_mode='r');lengths=[int(r['length']) for r in regions]
    else:
        if not args.backbone:raise ValueError('--backbone must point to the verified offline SaProt directory')
        for n,h in config['backbone']['files'].items():
            if sha(args.backbone/n)!=h['sha256']:raise ValueError('Backbone mismatch: '+n)
        chains=json.loads(args.chains.read_text(encoding='utf8'));cache={};lengths=[];x=np.zeros((len(regions),23,1280),np.float16)
        for j,r in enumerate(regions):
            key=r['chain'];start,end=int(r['start']),int(r['end']);tt=chains[key]['tokens']
            if not (0<=start<end<=len(tt) and 5<=end-start<=23):raise ValueError('Invalid zero-based half-open region')
            if key not in cache:cache[key]=encode_chain(tt,args.backbone)
            x[j,:end-start]=cache[key][start:end];lengths.append(end-start)
    members,mean=predict(x,lengths,heads)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['id','length','member_20261018','member_20261019','member_20261020','ensemble_score'])
        for r,n,p,s in zip(regions,lengths,members,mean):w.writerow([r['id'],n,*map(float,p),float(s)])
    print(json.dumps({'status':'OK','regions':len(regions),'model':'NetBCE2 frozen SaProt650M region classifier','probability_calibrated':False,'output':str(args.output)},ensure_ascii=False))

if __name__=='__main__':main()
