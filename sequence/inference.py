"""Independent CTX50 inference: explicit context/core scoring and fixed-length scanning.

Scores are ensemble means of three sigmoid probabilities, not calibrated probabilities.
"""
import math,argparse,os,json,time,hashlib,sys
from pathlib import Path
import numpy as np

ALPHABET='ACDEFGHIKLMNPQRSTVWY'
def peak_rss_bytes():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    except ImportError:
        try:
            import psutil
            memory=psutil.Process().memory_info();return getattr(memory,'peak_wset',memory.rss)
        except ImportError:return None
def build_context(sequence,start,end):
    if not (0<=start<end<=len(sequence) and 5<=end-start<=23):raise ValueError('Core must be5-23aa and inside supplied sequence')
    left=(50-(end-start))//2;right=50-(end-start)-left
    a,b=start-left,end+right;lp=max(0,-a);rp=max(0,b-len(sequence))
    letters=[None]*lp+list(sequence[max(0,a):min(len(sequence),b)])+[None]*rp
    codes=np.array([0 if x is None else ALPHABET.index(x)+1 if x in ALPHABET else 21 for x in letters],dtype=np.uint8)
    valid=codes!=0;core=np.zeros(50,dtype=bool);core[left:left+end-start]=True
    assert len(codes)==50 and valid[core].all()
    return dict(codes=codes,valid_mask=valid,core_mask=core,left_pad=lp,right_pad=rp,coverage=float(valid.mean()),core_start0=left,core_end0=left+end-start)
from reference_bands import offsets
def checked(path,digest):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError('Unexpected release file: '+path.name)
    return json.loads(data)

settings=checked(Path(__file__).with_name('references.json'),"a6d99e8d22fa3874e87f1531f37b3a63c06dee7c5c778460d43bbf90650c1ea6")

def scanning_requests(sequence,width=settings['defaultWindowLength']):
    if not 5 <= len(sequence) <= 1200 or set(sequence)-set(ALPHABET):
        raise ValueError('Invalid sequence for a website scan')
    n=min(width,len(sequence))
    return [(s,s+n,build_context(sequence,s,s+n)) for s in offsets(len(sequence),n,settings['maxWindowsPerSequence'])]

def profile_values(values):
    return [float(x) if np.isfinite(x) else None for x in values]

class Predictor:
    def __init__(self,backbone,checkpoints,device='cpu',threads=4,batch=128):
        self.device=device;self.batch=batch;self.started=time.monotonic()
        if device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
        import torch,ctx_common,ctx_model
        self.torch=torch;self.common=ctx_common
        ctx_common.model_path=lambda:str(backbone);ctx_model.model_path=lambda:str(backbone)
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        from transformers import EsmModel
        self.base=EsmModel.from_pretrained(str(backbone),local_files_only=True,add_pooling_layer=False).to(device).eval().requires_grad_(False)
        self.members=[]
        for checkpoint in checkpoints:
            net=ctx_model.Network('L','C0','gemm').to(device).eval()
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            net.load_trainable(state['model']);self.members.append(net);del state
        self.load_seconds=time.monotonic()-self.started
    def score(self,requests):
        torch=self.torch;all_scores=[];start=time.monotonic()
        if self.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for at in range(0,len(requests),self.batch):
                chunk=requests[at:at+self.batch];codes=np.stack([x['codes'] for x in chunk])
                tokens,attention=self.common.tokens_from_codes(codes,self.device)
                valid=torch.tensor(np.stack([x['valid_mask'] for x in chunk]),device=self.device)
                core=torch.tensor(np.stack([x['core_mask'] for x in chunk]),device=self.device)
                h=self.base.embeddings(input_ids=tokens,attention_mask=attention)
                ext=self.base.get_extended_attention_mask(attention,attention.shape)
                for block in self.base.encoder.layer[:25]:h=block(h,attention_mask=ext)[0]
                scores=[]
                for net in self.members:
                    if self.device.startswith('cuda'):
                        with torch.autocast('cuda',dtype=torch.bfloat16):logit=net(h,attention,valid,core)
                    else:logit=net(h,attention,valid,core)
                    # float64 sigmoid and arithmetic probability mean match analysis.
                    scores.append(torch.sigmoid(logit.double()).cpu().numpy())
                all_scores.append(np.stack(scores,axis=1))
        if self.device.startswith('cuda'):torch.cuda.synchronize()
        result=np.concatenate(all_scores) if all_scores else np.empty((0,3))
        return result,dict(seconds=time.monotonic()-start,requests=len(requests),device=self.device,load_seconds=self.load_seconds,
                           peak_CPU_RSS_bytes=peak_rss_bytes(),
                           peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if self.device.startswith('cuda') else None,
                           numerical_mode='FP32_prefix_BF16_tail' if self.device.startswith('cuda') else 'FP32',threads=torch.get_num_threads())

def main():
    p=argparse.ArgumentParser();p.add_argument('--backbone-dir',required=True);p.add_argument('--model-dir',default=str(Path(__file__).resolve().parent));p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['core','scan'],required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=128);p.add_argument('--window-length',type=int,choices=range(5,24),default=settings['defaultWindowLength']);a=p.parse_args()
    model=Path(a.model_dir);lock=checked(model/'calibration_lock.json','e116aebcf7e6d39c7b836fa371a7f8c5171499d80aa1189ca9f1a90b5724860c');checkpoints=[]
    for seed,choice in sorted(lock['selections'].items()):
        cp=model/'training'/f'CTX50_s{seed}'/choice['checkpoint']
        if hashlib.sha256(cp.read_bytes()).hexdigest()!=choice['checkpoint_sha256']:raise ValueError('Checkpoint mismatch: '+cp.name)
        checkpoints.append(cp)
    config_path=model/'config.json'
    expected=checked(config_path,'a063cdf1add83add18460e45abb821893d23c570ea523b9b27b555102915473b')['backbone_hashes']
    for name,h in expected.items():
        path=Path(a.backbone_dir)/name;digest=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(8388608),b''):digest.update(b)
        if digest.hexdigest()!=h:raise ValueError('Backbone/tokenizer identity mismatch: '+name)
    inputs=json.loads(Path(a.input).read_text(encoding='utf-8-sig'));requests=[];meta=[]
    if not isinstance(inputs,list) or not inputs:raise ValueError('Input must be a nonempty JSON list')
    ids=[x.get('id') for x in inputs]
    if any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=len(ids):raise ValueError('Each input must have a unique nonempty string id')
    for item in inputs:
        seq=''.join(item['sequence'].split()).upper()
        if not seq or not seq.isascii() or not seq.isalpha():raise ValueError('Supply ASCII amino-acid letters only; no silent deletion')
        if a.mode=='core':
            start,end=item['core_start0'],item['core_end0'];q=build_context(seq,start,end)
            requests.append(q);meta.append(dict(id=item['id'],start=start+1,end=end,sequence=seq[start:end],context_coverage=q['coverage'],left_pad=q['left_pad'],right_pad=q['right_pad'],
                context_status='FULL_REAL_50AA_CONTEXT' if q['coverage']==1 else 'CONTEXT_INSUFFICIENT_PAD_APPLIED',short_input_whole_core=False))
        else:
            for start,end,q in scanning_requests(seq,a.window_length):
                requests.append(q);meta.append(dict(id=item['id'],start=start+1,end=end,sequence=seq[start:end],context_coverage=q['coverage'],left_pad=q['left_pad'],right_pad=q['right_pad'],
                    context_status='FULL_REAL_50AA_CONTEXT' if q['coverage']==1 else 'CONTEXT_INSUFFICIENT_PAD_APPLIED',short_input_whole_core=len(seq)<=a.window_length))
    predictor=Predictor(a.backbone_dir,checkpoints,a.device,a.threads,a.batch);scores,timing=predictor.score(requests)
    for row,s in zip(meta,scores):row.update(member_scores=s.tolist(),ensemble_score=math.fsum(s.tolist())/3)
    profiles=[]
    if a.mode=='scan':
        for item in inputs:
            seq=''.join(item['sequence'].split()).upper();m=np.full(len(seq),np.nan);total=np.zeros(len(seq));count=np.zeros(len(seq),dtype=int)
            for row in meta:
                if row['id']!=item['id']:continue
                sl=slice(row['start']-1,row['end']);m[sl]=np.fmax(m[sl],row['ensemble_score']);total[sl]+=row['ensemble_score'];count[sl]+=1
            profiles.append(dict(id=item['id'],maximum=profile_values(m),mean=profile_values(np.divide(total,count,out=np.full(len(seq),np.nan),where=count>0)),covering_windows=count.tolist()))
    result=dict(windowLength=a.window_length if a.mode=="scan" else None,mode=a.mode,member_seeds=[20260915,20260916,20260917],coordinates='one_based_inclusive; explicit core input iszero_based_half_open',windows=meta,position_summaries=profiles,
                note='Window aggregates are display summaries, not learned per-residue probabilities; not an epitope boundary detector',timing=timing)
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(timing))
if __name__=='__main__':main()
