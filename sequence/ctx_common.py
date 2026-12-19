"""Run-local utilities; never import a legacy execution guard or mutate a legacy run."""
import os
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                  NUMEXPR_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import datetime, hashlib, json, math, random, time, signal, sys
from pathlib import Path
import numpy as np
RUN=Path(__file__).resolve().parent
SEEDS=[20260915,20260916,20260917]

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def model_path():raise RuntimeError('Supply the verified backbone through the inference entry point.')
def identity():
    p=Path('/proc')/str(os.getpid());s=(p/'stat').read_text().split(') ',1)[1].split()
    return dict(pid=os.getpid(),start_ticks=int(s[19]),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip())
def setup(seed,gpu=True):
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    cpus=sorted(os.sched_getaffinity(0));lane=int(os.environ.get('CTX_LANE','0'))
    os.sched_setaffinity(0,set(cpus[22+lane*2:24+lane*2] if len(cpus)>=28 else cpus[:2]))
    reset_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    if gpu:assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
def reset_seed(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def verify_code():
    for name,h in read(RUN/'code_manifest.json').items():assert sha(RUN/name)==h,('CODE_CHANGED',name)
def metrics(y,s):
    from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,auc
    y=np.asarray(y);s=np.asarray(s,dtype=np.float64)
    assert s.shape==y.shape and np.isfinite(s).all()
    if len(set(y.tolist()))<2:return dict(n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),status='NOT_ESTIMABLE',AP=None,ROC_AUC=None,PR_AUC=None)
    p,r,_=precision_recall_curve(y,s)
    return dict(n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),AP=float(average_precision_score(y,s)),ROC_AUC=float(roc_auc_score(y,s)),PR_AUC=float(auc(r,p)),status='ESTIMABLE')
def selection_key(v):
    m=v['metrics'];return ((m['ROC_AUC']+m['PR_AUC'])/2,m['PR_AUC'],-v['step'])
class Sampler:
    def __init__(self,indices,seed):self.indices=indices;self.seed=seed;self.cached_epoch=None
    def batch(self,epoch,offset,n=512):
        parts=[]
        while n:
            if self.cached_epoch!=epoch:self.order=np.random.default_rng(self.seed+epoch).permutation(self.indices);self.cached_epoch=epoch
            count=min(n,len(self.indices)-offset);parts.append(self.order[offset:offset+count]);offset+=count;n-=count
            if offset==len(self.indices):epoch+=1;offset=0
        return np.concatenate(parts),epoch,offset
def tokens_from_codes(codes,device):
    import torch
    vocab=(Path(model_path())/'vocab.txt').read_text().splitlines();lookup={x:i for i,x in enumerate(vocab)}
    alphabet=['<pad>']+list('ACDEFGHIKLMNPQRSTVWY')+['X']
    lut=np.array([lookup[x] for x in alphabet],dtype=np.int64)
    t=np.full((len(codes),52),lookup['<pad>'],dtype=np.int64)
    t[:,0]=lookup['<cls>'];t[:,-1]=lookup['<eos>'];t[:,1:-1]=lut[codes]
    attention=t!=lookup['<pad>']
    return torch.from_numpy(t).to(device),torch.from_numpy(attention).to(device)
def data(split):
    d=RUN/'data'/split
    return {k:np.load(d/(k+'.npy'),mmap_mode='r') for k in ['codes','valid_mask','core_mask','labels','indices']}
def atomic_npy(p,arr):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp')
    with q.open('wb') as f:np.save(f,arr,allow_pickle=False)
    q.replace(p)
