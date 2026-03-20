# ── Cell 0.1: Install dependencies ─────────────────────────────────────────
!pip install -q torch torchvision scipy Pillow pandas matplotlib seaborn
print("✓ Dependencies ready")

# ── Cell 0.2: GPU check ─────────────────────────────────────────────────────
import torch, os, time, warnings
warnings.filterwarnings('ignore')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device : {device}")
if device == 'cuda':
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("⚠ No GPU detected — runtime will be ~10x slower")

# ── Cell 0.3: Global configuration ─────────────────────────────────────────
# Set QUICK_MODE=True to run a fast preview (~45 min, lower quality)
# Set QUICK_MODE=False for full publication-quality results (~8-10h)

QUICK_MODE   = False   # ← change to True for a quick test run

HASH_BITS    = 32
EPOCHS       = 10  if QUICK_MODE else 50
AT_EPOCHS    = 10  if QUICK_MODE else 50
N_CERT       = 500 if QUICK_MODE else 10000
BATCH_SIZE   = 128
DATA_ROOT    = './data'
CKPT_DIR     = './checkpoints'
AT_CKPT_DIR  = './checkpoints_AT'
CERT_DIR     = './cert_results'
FIG_DIR      = './paper_figures'
EPS_LIST     = [4/255, 8/255]
PGD_STEPS    = 20
SIGMA_LIST   = [0.12, 0.25, 0.50, 1.00]
HAMMING_TS   = list(range(0, HASH_BITS//4 + 1))  # t = 0..8

for d in [CKPT_DIR, AT_CKPT_DIR, CERT_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

print(f"Quick mode : {QUICK_MODE}")
print(f"Epochs     : {EPOCHS}  |  AT epochs: {AT_EPOCHS}")
print(f"Cert N     : {N_CERT}  |  Hash bits: {HASH_BITS}")
print(f"Figures    → {FIG_DIR}/")

# ── Cell 1.1: Backbone + all model classes ──────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

def _make_backbone(hash_bits):
    net = resnet18(weights=None)
    net.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc      = nn.Linear(512, hash_bits)
    return net

class STESign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):   return x.sign()
    @staticmethod
    def backward(ctx, g):  return g.clamp(-1, 1)
ste_sign = STESign.apply

class DSHNet(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
    def forward(self, x):  return self.backbone(x)
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()

class DPSHNet(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
    def forward(self, x):  return self.backbone(x)
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()

class HashNetModel(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits); self.alpha = 1.0
    def forward(self, x):  return torch.tanh(self.alpha * self.backbone(x))
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()
    def step_alpha(self, delta=0.1, max_alpha=10.0):
        self.alpha = min(self.alpha + delta, max_alpha)

class DHNNet(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
    def forward(self, x):  return torch.tanh(self.backbone(x))
    @torch.no_grad()
    def get_hash(self, x): return torch.tanh(self.backbone(x)).sign()

class GreedyHashNet(nn.Module):
    def __init__(self, hash_bits=32, num_classes=10, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone   = _make_backbone(hash_bits)
        self.classifier = nn.Linear(hash_bits, num_classes)
    def forward(self, x):
        u = self.backbone(x); return u, ste_sign(u)
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()

class CSQNet(nn.Module):
    def __init__(self, hash_bits=32, num_classes=10, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
        self.register_buffer('centers', torch.sign(torch.randn(num_classes, hash_bits)))
    def forward(self, x):  return torch.tanh(self.backbone(x))
    @torch.no_grad()
    def get_hash(self, x): return torch.tanh(self.backbone(x)).sign()
    def get_center(self, labels): return self.centers[labels]

MODEL_REGISTRY = {
    'DSH': DSHNet, 'DPSH': DPSHNet, 'HashNet': HashNetModel,
    'DHN': DHNNet, 'GreedyHash': GreedyHashNet, 'CSQ': CSQNet
}
def build_model(name, hash_bits=32, **kw):
    return MODEL_REGISTRY[name](hash_bits=hash_bits, **kw)

print("✓ All 6 model classes defined")

# ── Cell 2.1: Dataset splits ────────────────────────────────────────────────
import torchvision, torchvision.transforms as T
import numpy as np
from torch.utils.data import DataLoader, Dataset

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2023, 0.1994, 0.2010)

train_tfm = T.Compose([T.RandomCrop(32,padding=4), T.RandomHorizontalFlip(),
                        T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
test_tfm  = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])

class HashDS(Dataset):
    def __init__(self, base, indices, tfm=None):
        self.base = base; self.idx = indices; self.tfm = tfm
        self.targets = torch.tensor([base.targets[i] for i in indices], dtype=torch.long)
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        img, lbl = self.base[self.idx[i]]
        return self.tfm(img) if self.tfm else img, lbl

def get_splits(data_root='./data', seed=42):
    rng = np.random.default_rng(seed)
    raw_tr = torchvision.datasets.CIFAR10(data_root, train=True,  download=True, transform=None)
    raw_te = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=None)
    tl, el = np.array(raw_tr.targets), np.array(raw_te.targets)
    q_idx = np.concatenate([rng.choice(np.where(el==c)[0], 100, replace=False) for c in range(10)])
    tr_idx = np.concatenate([rng.choice(np.where(tl==c)[0], 500, replace=False) for c in range(10)])
    db_idx = np.arange(len(raw_tr))
    return {
        'query':    HashDS(raw_te, q_idx,  test_tfm),
        'train':    HashDS(raw_tr, tr_idx, train_tfm),
        'database': HashDS(raw_tr, db_idx, test_tfm),
    }

splits  = get_splits(DATA_ROOT)
loaders = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=(k=='train'),
                          num_workers=2, pin_memory=True)
           for k, v in splits.items()}
print(f"✓ Query: {len(splits['query'])}  Train: {len(splits['train'])}  DB: {len(splits['database'])}")

# ── Cell 3.1: Loss functions ────────────────────────────────────────────────
def sim_matrix(la, lb):
    return (la.unsqueeze(1)==lb.unsqueeze(0)).float()

def pairwise_ll(inner, S):
    return -(S * inner - F.softplus(inner)).mean()

def dsh_loss(u, y):
    S = 2*sim_matrix(y,y)-1; inner = u@u.T
    return torch.clamp(2.0 - S*inner, min=0).mean() + 0.01*(u.abs()-1).pow(2).mean()

def dpsh_loss(u, y):
    S = sim_matrix(y,y); inner = (u@u.T)/2
    return pairwise_ll(inner,S) + 0.1*(u - u.sign().detach()).pow(2).mean()

def hashnet_loss(u, y):
    S = sim_matrix(y,y)
    np_, nn_ = S.sum().clamp(1), (1-S).sum().clamp(1); nt = S.numel()
    w = S*(nt/np_)+(1-S)*(nt/nn_); w = w/w.mean()
    inner = (u@u.T)/2
    return -(w*(S*inner - F.softplus(inner))).mean()

def dhn_loss(u, y):
    S = sim_matrix(y,y); inner = (u@u.T)/2
    return pairwise_ll(inner,S) + 0.1*(u.pow(2)-1).pow(2).mean()

def greedyhash_loss(u, b, y, clf):
    ce = F.cross_entropy(clf(b), y)
    bc = b - b.mean(0,keepdim=True)
    corr = bc.T@bc/b.shape[0]
    I = torch.eye(corr.shape[0], device=corr.device)
    return ce + 0.1*(corr-I).pow(2).mean()

def csq_loss(u, y, centers):
    ct = centers[y]
    quant = (u-ct).pow(2).mean()
    S = sim_matrix(y,y); inner = (u@u.T)/2
    return quant + 1e-4*pairwise_ll(inner,S)

def compute_loss(method, model, u, y):
    if method=='DSH':        return dsh_loss(u, y)
    if method=='DPSH':       return dpsh_loss(u, y)
    if method=='HashNet':    return hashnet_loss(u, y)
    if method=='DHN':        return dhn_loss(u, y)
    if method=='GreedyHash': return greedyhash_loss(u[0], u[1], y, model.classifier)
    if method=='CSQ':        return csq_loss(u, y, model.centers)

print("✓ Loss functions defined")

# ── Cell 3.2: Training loop ─────────────────────────────────────────────────
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path

LR_MAP = {'DSH':1e-4,'DPSH':1e-4,'HashNet':1e-4,'DHN':1e-4,'GreedyHash':1e-3,'CSQ':1e-4}

def train_model(model, loader, method, epochs, device, ckpt_dir, verbose=True):
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR_MAP[method], weight_decay=1e-4)
    sch   = CosineAnnealingLR(opt, T_max=epochs, eta_min=LR_MAP[method]*0.01)
    best  = float('inf'); history = []
    for ep in range(1, epochs+1):
        model.train(); tot = 0.
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = compute_loss(method, model, model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if method=='HashNet': model.step_alpha(0.005)
            tot += loss.item()
        sch.step(); avg = tot/len(loader); history.append(avg)
        if avg < best:
            best = avg
            torch.save({'state_dict':model.state_dict(),'epoch':ep,'loss':avg},
                       f'{ckpt_dir}/{method}_best.pt')
        if verbose and (ep%10==0 or ep==1):
            print(f"  [{method}] ep {ep:3d}/{epochs}  loss={avg:.4f}")
    return history

print("✓ Training loop ready")

# ── Cell 3.3: Train all 6 deep methods ──────────────────────────────────────
import os

DEEP_METHODS = ['DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']
trained_models = {}

for method in DEEP_METHODS:
    ckpt = f'{CKPT_DIR}/{method}_best.pt'
    extra = dict(num_classes=10) if method in ('GreedyHash','CSQ') else {}
    model = build_model(method, hash_bits=HASH_BITS, **extra)

    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location='cpu')['state_dict'])
        print(f"  ✓ Loaded {method} from checkpoint")
    else:
        print(f"\n{'─'*50}\n  Training {method} ({EPOCHS} epochs)\n{'─'*50}")
        train_model(model, loaders['train'], method, EPOCHS, device, CKPT_DIR)

    trained_models[method] = model.to(device).eval()

print("\n✓ All models ready")

# ── Cell 4.1: Metrics ───────────────────────────────────────────────────────
@torch.no_grad()
def compute_all_hashes(model, loader, device):
    model.eval(); hs, ls = [], []
    for x, y in loader:
        hs.append(model.get_hash(x.to(device)).cpu()); ls.append(y)
    return torch.cat(hs), torch.cat(ls)

def mean_average_precision(qh, ql, dh, dl, top_k=1000):
    aps = []
    for i in range(len(qh)):
        dists = (qh[i] != dh).float().sum(-1)
        idx   = dists.argsort()[:top_k]
        rel   = (dl[idx] == ql[i]).float()
        nr    = rel.sum().item()
        if nr == 0: continue
        cumsum = torch.cumsum(rel, 0)
        ranks  = torch.arange(1, len(rel)+1, dtype=torch.float)
        ap     = (cumsum/ranks * rel).sum() / nr
        aps.append(ap.item())
    return float(np.mean(aps)) if aps else 0.

def bit_flip_rate(hc, ha):
    return (hc != ha).float().mean().item()

def asr_evasion(hc, ha, threshold=None):
    k = hc.shape[-1]; threshold = threshold or k//4
    return ((hc != ha).float().sum(-1) > threshold).float().mean().item()

def asr_collision(ha, ht, threshold=None):
    k = ha.shape[-1]; threshold = threshold or k//8
    return ((ha != ht).float().sum(-1) <= threshold).float().mean().item()

print("✓ Metrics defined")

# ── Cell 4.2: Attacks ───────────────────────────────────────────────────────
def get_emb(model, x):
    out = model(x)
    return out[0] if isinstance(out, tuple) else out

def fgsm_evasion(model, x, eps, method=''):
    model.eval(); x = x.detach()
    with torch.no_grad(): u0 = get_emb(model, x)
    xadv = x.clone().requires_grad_(True)
    with torch.enable_grad():
        loss = -F.mse_loss(get_emb(model, xadv), u0)
        loss.backward()
    return (x + eps*xadv.grad.sign()).clamp(0,1).detach()

def pgd_evasion(model, x, eps, alpha=None, steps=20, method=''):
    model.eval(); alpha = alpha or eps/4; x = x.detach()
    with torch.no_grad(): u0 = get_emb(model, x)
    xadv = (x + torch.zeros_like(x).uniform_(-eps, eps)).clamp(0,1)
    for _ in range(steps):
        xadv = xadv.detach().requires_grad_(True)
        with torch.enable_grad():
            loss = -F.mse_loss(get_emb(model, xadv), u0)
            loss.backward()
        xadv = (xadv - alpha*xadv.grad.sign()).detach()
        xadv = (x + (xadv-x).clamp(-eps, eps)).clamp(0, 1)
    return xadv.detach()

def pgd_collision(model, x, xt, eps, alpha=None, steps=20, method=''):
    model.eval(); alpha = alpha or eps/4; x = x.detach(); xt = xt.detach()
    with torch.no_grad(): ut = get_emb(model, xt)
    xadv = x.clone()
    for _ in range(steps):
        xadv = xadv.detach().requires_grad_(True)
        with torch.enable_grad():
            loss = F.mse_loss(get_emb(model, xadv), ut)
            loss.backward()
        xadv = (xadv - alpha*xadv.grad.sign()).detach()
        xadv = (x + (xadv-x).clamp(-eps, eps)).clamp(0, 1)
    return xadv.detach()

print("✓ Attacks defined")

# ── Cell 5.1: Surrogate for classic hashes ──────────────────────────────────
from torchvision.models import resnet18 as _resnet18

def build_surrogate(device):
    ckpt = 'surrogate_ckpt.pt'
    net = _resnet18(weights=None)
    net.conv1 = nn.Conv2d(3,64,3,1,1,bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(512,10)
    net = net.to(device)
    if os.path.exists(ckpt):
        net.load_state_dict(torch.load(ckpt, map_location=device))
        print("  ✓ Surrogate loaded"); net.eval(); return net
    print("  Training surrogate (20 epochs)...")
    tfm = T.Compose([T.RandomCrop(32,padding=4),T.RandomHorizontalFlip(),
                     T.ToTensor(),T.Normalize(CIFAR_MEAN,CIFAR_STD)])
    ds  = torchvision.datasets.CIFAR10(DATA_ROOT,True,download=True,transform=tfm)
    ld  = DataLoader(ds,256,shuffle=True,num_workers=2,pin_memory=True)
    opt = torch.optim.SGD(net.parameters(),0.1,momentum=0.9,weight_decay=5e-4)
    sch = CosineAnnealingLR(opt,20,eta_min=1e-4)
    net.train()
    for ep in range(1,21):
        tot=0.
        for x,y in ld:
            x,y=x.to(device),y.to(device); opt.zero_grad()
            loss=F.cross_entropy(net(x),y); loss.backward(); opt.step(); tot+=loss.item()
        sch.step()
        if ep%5==0: print(f"    ep {ep}/20  loss={tot/len(ld):.3f}")
    torch.save(net.state_dict(),ckpt); net.eval(); return net

surrogate = build_surrogate(device)

# ── Cell 5.2: Classic hash evaluation ───────────────────────────────────────
from scipy.fft import dct
from PIL import Image

_CMEAN = np.array([0.4914,0.4822,0.4465],dtype=np.float32)
_CSTD  = np.array([0.2023,0.1994,0.2010],dtype=np.float32)

def tensor_to_pil(x):
    x = x.detach().cpu().float()
    if x.dim()==4: x=x[0]
    img = x.permute(1,2,0).numpy()*_CSTD+_CMEAN
    return Image.fromarray(np.clip(img*255,0,255).astype(np.uint8))

def phash_batch(imgs, hash_size=8):
    if isinstance(imgs, torch.Tensor): imgs=[tensor_to_pil(imgs[i]) for i in range(len(imgs))]
    codes=[]
    for img in imgs:
        sz=hash_size*4; a=np.array(img.convert('L').resize((sz,sz),Image.LANCZOS),dtype=np.float32)
        d=dct(dct(a,axis=0,norm='ortho'),axis=1,norm='ortho')[:hash_size,:hash_size]
        codes.append(np.where(d.flatten()>np.median(d),1,-1).astype(np.int8))
    return torch.from_numpy(np.stack(codes)).float()

def dhash_batch(imgs, hash_size=8):
    if isinstance(imgs, torch.Tensor): imgs=[tensor_to_pil(imgs[i]) for i in range(len(imgs))]
    codes=[]
    for img in imgs:
        a=np.array(img.convert('L').resize((hash_size+1,hash_size),Image.LANCZOS),dtype=np.float32)
        codes.append(np.where((a[:,1:]>a[:,:-1]).flatten(),1,-1).astype(np.int8))
    return torch.from_numpy(np.stack(codes)).float()

def surrogate_fgsm(surr, x, y, eps, device):
    surr.eval(); xd=x.to(device).clone().detach().requires_grad_(True); yd=y.to(device)
    with torch.enable_grad(): F.cross_entropy(surr(xd),yd).backward()
    return (xd + eps*xd.grad.sign()).clamp(0,1).detach().cpu()

def eval_classic(hash_fn, loader, surr, eps_list, device, hash_size=5):
    ch_all,lab_all=[],[]
    fgsm_h={e:[] for e in eps_list}; pgd_h={e:[] for e in eps_list}
    for x,y in loader:
        ch_all.append(hash_fn(x,hash_size)); lab_all.append(y)
        for eps in eps_list:
            xf = surrogate_fgsm(surr, x, y, eps, device)
            fgsm_h[eps].append(hash_fn(xf,hash_size))
            # PGD surrogate: 10 steps
            xp = x.clone(); xorig=x.clone()
            for _ in range(10):
                xp=xp.detach().requires_grad_(True).to(device)
                with torch.enable_grad(): F.cross_entropy(surr(xp),y.to(device)).backward()
                xp=(xp+eps/4*xp.grad.sign()).detach().cpu()
                xp=(xorig+(xp-xorig).clamp(-eps,eps)).clamp(0,1)
            pgd_h[eps].append(hash_fn(xp,hash_size))
    hc=torch.cat(ch_all); lab=torch.cat(lab_all)
    mAP=mean_average_precision(hc,lab,hc,lab,top_k=100)
    res={'clean_mAP':mAP}
    for eps in eps_list:
        tag=f'eps{int(eps*255)}'
        hf=torch.cat(fgsm_h[eps]); hp=torch.cat(pgd_h[eps])
        res[f'FGSM_{tag}']={'bit_flip_rate':bit_flip_rate(hc,hf),'asr_evasion':asr_evasion(hc,hf)}
        res[f'PGD_{tag}'] ={'bit_flip_rate':bit_flip_rate(hc,hp),'asr_evasion':asr_evasion(hc,hp)}
    return res

print("Evaluating pHash and dHash (surrogate attacks)...")
hash_size = max(4, min(8, int(HASH_BITS**0.5)))
classic_results = {}
for name,fn in [('pHash',phash_batch),('dHash',dhash_batch)]:
    print(f"  {name}...")
    classic_results[name] = eval_classic(fn,loaders['query'],surrogate,EPS_LIST,device,hash_size)
    print(f"  {name} mAP={classic_results[name]['clean_mAP']:.4f}")
print("✓ Classic hash evaluation done")

# ── Cell 5.3: Deep method evaluation ────────────────────────────────────────
def eval_deep(model, method, q_loader, db_loader, device, eps_list):
    model.eval()
    qh,ql = compute_all_hashes(model,q_loader,device)
    dh,dl = compute_all_hashes(model,db_loader,device)
    res   = {'clean_mAP': mean_average_precision(qh,ql,dh,dl,top_k=1000)}
    for eps in eps_list:
        tag=f'eps{int(eps*255)}'
        bfr_f,asr_f,bfr_p,asr_p=[],[],[],[]
        for x,_ in q_loader:
            x=x.to(device)
            with torch.no_grad(): hc=model.get_hash(x).cpu()
            xf=fgsm_evasion(model,x,eps,method)
            with torch.no_grad(): hf=model.get_hash(xf).cpu()
            bfr_f.append(bit_flip_rate(hc,hf)); asr_f.append(asr_evasion(hc,hf))
            xp=pgd_evasion(model,x,eps,steps=PGD_STEPS,method=method)
            with torch.no_grad(): hp=model.get_hash(xp).cpu()
            bfr_p.append(bit_flip_rate(hc,hp)); asr_p.append(asr_evasion(hc,hp))
        res[f'FGSM_{tag}']={'bit_flip_rate':float(np.mean(bfr_f)),'asr_evasion':float(np.mean(asr_f))}
        res[f'PGD_{tag}'] ={'bit_flip_rate':float(np.mean(bfr_p)),'asr_evasion':float(np.mean(asr_p))}
    return res

all_results = dict(classic_results)
for method, model in trained_models.items():
    print(f"  Evaluating {method}...")
    all_results[method] = eval_deep(model,method,loaders['query'],loaders['database'],device,EPS_LIST)
    r=all_results[method]
    print(f"    mAP={r['clean_mAP']:.4f}  FGSM_eps8 ASR={r.get('FGSM_eps8',{}).get('asr_evasion',0):.3f}  PGD_eps8 ASR={r.get('PGD_eps8',{}).get('asr_evasion',0):.3f}")

print("\n✓ Full benchmark evaluation complete")

# ── Cell 6.1: Figure 1 — Clean mAP bar chart ────────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
plt.rcParams.update({'font.size':11,'figure.dpi':150,'axes.spines.top':False,
                     'axes.spines.right':False})

METHOD_ORDER   = ['pHash','dHash','DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']
METHOD_COLORS  = {'pHash':'#90A4AE','dHash':'#78909C',
                  'DSH':'#42A5F5','DPSH':'#1E88E5','HashNet':'#D32F2F',
                  'DHN':'#7B1FA2','GreedyHash':'#388E3C','CSQ':'#F57C00'}

def get_val(d, key, subkey):
    return d.get(key,{}).get(subkey,0) if isinstance(d.get(key),dict) else 0

methods   = [m for m in METHOD_ORDER if m in all_results]
maps      = [all_results[m]['clean_mAP'] for m in methods]
fgsm_asr8 = [get_val(all_results[m],'FGSM_eps8','asr_evasion') for m in methods]
pgd_bfr8  = [get_val(all_results[m],'PGD_eps8', 'bit_flip_rate') for m in methods]
pgd_asr8  = [get_val(all_results[m],'PGD_eps8', 'asr_evasion') for m in methods]

fig, axes = plt.subplots(1,3,figsize=(16,5))
colors = [METHOD_COLORS[m] for m in methods]

for ax,(vals,title,ylabel,ylim) in zip(axes,[
    (maps,     'Clean mAP @ Hamming ≤ 2',         'mAP',                (0,0.75)),
    (fgsm_asr8,'FGSM Evasion ASR (ε=8/255)',       'Attack Success Rate',(0,1.05)),
    (pgd_bfr8, 'PGD-20 Bit Flip Rate (ε=8/255)',   'Bit Flip Rate',      (0,0.7)),
]):
    bars=ax.bar(methods,vals,color=colors,edgecolor='white',linewidth=0.5,width=0.65)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{v:.3f}',ha='center',va='bottom',fontsize=8.5,fontweight='bold')
    ax.set_title(title,fontsize=13,fontweight='bold',pad=10)
    ax.set_ylabel(ylabel,fontsize=11)
    ax.set_ylim(*ylim)
    ax.set_xticklabels(methods,rotation=30,ha='right',fontsize=10)
    ax.yaxis.grid(True,alpha=0.3,linestyle='--')
    ax.set_axisbelow(True)
    # Shade classic vs deep
    ax.axvspan(-0.5,1.5,alpha=0.07,color='gray',label='Classical')
    ax.axvspan(1.5,len(methods)-0.5,alpha=0.05,color='blue',label='Deep')

legend_patches = [mpatches.Patch(color='gray',alpha=0.4,label='Classical'),
                  mpatches.Patch(color='blue',alpha=0.3,label='Deep CNN')]
axes[0].legend(handles=legend_patches,fontsize=9,loc='upper left')
plt.suptitle('Vulnerability Benchmark — CIFAR-10, k=32',fontsize=14,fontweight='bold',y=1.02)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig1_benchmark_overview.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig1_benchmark_overview.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 1 saved")

# ── Cell 6.2: Figure 2 — Vulnerability curves (ASR vs ε) ───────────────────
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()
eps_sweep = [1/255, 2/255, 4/255, 8/255, 16/255]
eps_labels = ['1/255','2/255','4/255','8/255','16/255']

for idx, (method, model) in enumerate(trained_models.items()):
    ax = axes[idx]
    bfr_c, asr_c = [], []
    model.eval()
    # Use first query batch only for speed
    x_batch, _ = next(iter(loaders['query']))
    x_batch = x_batch.to(device)
    with torch.no_grad(): hc = model.get_hash(x_batch).cpu()

    for eps in eps_sweep:
        xp = pgd_evasion(model, x_batch, eps, steps=20, method=method)
        with torch.no_grad(): hp = model.get_hash(xp).cpu()
        bfr_c.append(bit_flip_rate(hc,hp))
        asr_c.append(asr_evasion(hc,hp))

    ax2 = ax.twinx()
    ax.plot(eps_labels, bfr_c, 'o-', color='royalblue', lw=2, ms=7, label='BFR')
    ax2.plot(eps_labels, asr_c, 's--', color='crimson',   lw=2, ms=7, label='ASR')
    ax.set_ylim(0,0.7); ax2.set_ylim(0,1.05)
    ax.set_ylabel('Bit Flip Rate', color='royalblue', fontsize=9)
    ax2.set_ylabel('Evasion ASR',  color='crimson',   fontsize=9)
    ax.set_title(f'{method}', fontsize=12, fontweight='bold')
    ax.set_xlabel('ε', fontsize=10)
    ax.tick_params(axis='x', rotation=30)
    ax.yaxis.label.set_color('royalblue'); ax2.yaxis.label.set_color('crimson')
    ax.grid(alpha=0.3)
    lines = [plt.Line2D([0],[0],color='royalblue',lw=2,label='BFR'),
             plt.Line2D([0],[0],color='crimson',lw=2,ls='--',label='ASR')]
    ax.legend(handles=lines, fontsize=8, loc='upper left')

# Hide unused subplot
for i in range(len(trained_models), len(axes)): axes[i].set_visible(False)

plt.suptitle('Vulnerability Curves: Bit Flip Rate & Evasion ASR vs Perturbation Budget',
             fontsize=14,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig2_vulnerability_curves.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig2_vulnerability_curves.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 2 saved")

# ── Cell 6.3: Figure 3 — Adversarial example visualisation ─────────────────
import torchvision.utils as vutils

CMEAN_T = torch.tensor(CIFAR_MEAN).view(3,1,1)
CSTD_T  = torch.tensor(CIFAR_STD ).view(3,1,1)
def unnorm(x): return (x.cpu()*CSTD_T+CMEAN_T).clamp(0,1)

model_vis = trained_models['HashNet']
x_batch, y_batch = next(iter(loaders['query']))
x_show = x_batch[:8].to(device)

x_fgsm = fgsm_evasion(model_vis, x_show, 8/255)
x_pgd  = pgd_evasion(model_vis,  x_show, 8/255, steps=20)
pert   = (x_pgd - x_show).abs()*10

rows   = [unnorm(x_show), unnorm(x_fgsm), unnorm(x_pgd), unnorm(pert)]
labels = ['Clean','FGSM (ε=8/255)','PGD-20 (ε=8/255)','Perturbation ×10']
fig, axes = plt.subplots(4, 8, figsize=(16, 8))

for row_i, (row, lbl) in enumerate(zip(rows, labels)):
    for col_i in range(8):
        img = row[col_i].permute(1,2,0).numpy()
        axes[row_i][col_i].imshow(img)
        axes[row_i][col_i].axis('off')
    axes[row_i][0].set_ylabel(lbl, fontsize=10, fontweight='bold',
                               rotation=0, ha='right', va='center', labelpad=60)

plt.suptitle('Adversarial Examples — HashNet (CIFAR-10 airplane class)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig3_adversarial_examples.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig3_adversarial_examples.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 3 saved")

# ── Cell 7.1: Evaluate collision ASR for all methods ────────────────────────
def eval_collision(model, method, q_loader, device, eps_list):
    model.eval(); res={}
    for eps in eps_list:
        tag=f'eps{int(eps*255)}'; asr_list=[]
        for x,y in q_loader:
            x,y=x.to(device),y.to(device)
            # pick in-batch negatives
            neg_idx=[]
            for i in range(len(y)):
                cands=((y!=y[i]).nonzero(as_tuple=True)[0])
                neg_idx.append(cands[torch.randint(len(cands),(1,))].item() if len(cands) else (i+1)%len(y))
            x_neg=x[torch.tensor(neg_idx)]
            with torch.no_grad(): ht=model.get_hash(x_neg).cpu()
            xc=pgd_collision(model,x,x_neg,eps,steps=10)
            with torch.no_grad(): hc=model.get_hash(xc).cpu()
            asr_list.append(asr_collision(hc,ht))
        res[f'collision_asr_{tag}']=float(np.mean(asr_list))
    return res

print("Evaluating collision ASR for all deep methods...")
collision_results={}
for method,model in trained_models.items():
    collision_results[method]=eval_collision(model,method,loaders['query'],device,EPS_LIST)
    print(f"  {method}: {collision_results[method]}")
print("✓ Collision evaluation done")

# ── Cell 8.1: AT inner loop helpers ─────────────────────────────────────────
def _freeze(model): [p.requires_grad_(False) for p in model.parameters()]
def _unfreeze(model): [p.requires_grad_(True) for p in model.parameters()]

def inner_pgd_evasion(model, x, eps, alpha, steps):
    model.eval(); x=x.detach()
    with torch.no_grad(): u0=get_emb(model,x)
    _freeze(model)
    xadv=(x+torch.zeros_like(x).uniform_(-eps,eps)).clamp(0,1)
    for _ in range(steps):
        xadv=xadv.detach().requires_grad_(True)
        with torch.enable_grad():
            loss=-F.mse_loss(get_emb(model,xadv),u0); loss.backward()
        xadv=(xadv-alpha*xadv.grad.sign()).detach()
        xadv=(x+(xadv-x).clamp(-eps,eps)).clamp(0,1)
    _unfreeze(model); model.train(); return xadv.detach()

def inner_pgd_collision(model, x, xneg, eps, alpha, steps):
    model.eval(); x=x.detach(); xneg=xneg.detach()
    with torch.no_grad(): uneg=get_emb(model,xneg)
    _freeze(model); xadv=x.clone()
    for _ in range(steps):
        xadv=xadv.detach().requires_grad_(True)
        with torch.enable_grad():
            loss=F.mse_loss(get_emb(model,xadv),uneg); loss.backward()
        xadv=(xadv-alpha*xadv.grad.sign()).detach()
        xadv=(x+(xadv-x).clamp(-eps,eps)).clamp(0,1)
    _unfreeze(model); model.train(); return xadv.detach()

def sample_negatives(x, y):
    n=x.shape[0]; neg=[]
    for i in range(n):
        c=((y!=y[i]).nonzero(as_tuple=True)[0])
        neg.append(c[torch.randint(len(c),(1,))].item() if len(c) else (i+1)%n)
    return x[torch.tensor(neg)]

print("✓ AT helpers defined")

# ── Cell 8.2: AT training epochs ────────────────────────────────────────────
def at_standard_epoch(model,loader,opt,method,device,eps,alpha,steps,lam):
    model.train(); tot_c=tot_a=0.; nb=len(loader)
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        xadv=inner_pgd_evasion(model,x,eps,alpha,steps)
        model.train(); opt.zero_grad()
        lc=compute_loss(method,model,model(x),y)
        la=compute_loss(method,model,model(xadv),y)
        (lc+lam*la).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        if method=='HashNet': model.step_alpha(0.005)
        tot_c+=lc.item(); tot_a+=la.item()
    return {'clean_loss':tot_c/nb,'adv_loss':tot_a/nb,'total_loss':(tot_c+lam*tot_a)/nb}

def at_trades_epoch(model,loader,opt,method,device,eps,alpha,steps,beta):
    model.train(); tot_c=tot_k=0.; nb=len(loader)
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        model.eval()
        with torch.no_grad(): u0=get_emb(model,x)
        p0=torch.sigmoid(u0).clamp(1e-6,1-1e-6)
        _freeze(model)
        xadv=(x+torch.zeros_like(x).uniform_(-eps,eps)).clamp(0,1)
        for _ in range(steps):
            xadv=xadv.detach().requires_grad_(True)
            with torch.enable_grad():
                pa=torch.sigmoid(get_emb(model,xadv)).clamp(1e-6,1-1e-6)
                kl=(pa*(pa.log()-p0.log())+(1-pa)*((1-pa).log()-(1-p0).log())).mean()
                (-kl).backward()
            xadv=(xadv+alpha*xadv.grad.sign()).detach()
            xadv=(x+(xadv-x).clamp(-eps,eps)).clamp(0,1)
        _unfreeze(model); model.train(); opt.zero_grad()
        u=model(x); lc=compute_loss(method,model,u,y)
        ua=get_emb(model,xadv); pa=torch.sigmoid(ua).clamp(1e-6,1-1e-6)
        with torch.no_grad(): pc=torch.sigmoid(get_emb(model,x)).clamp(1e-6,1-1e-6)
        lk=(pa*(pa.log()-pc.log())+(1-pa)*((1-pa).log()-(1-pc).log())).mean()
        (lc+beta*lk).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        if method=='HashNet': model.step_alpha(0.005)
        tot_c+=lc.item(); tot_k+=lk.item()
    return {'clean_loss':tot_c/nb,'kl_loss':tot_k/nb,'total_loss':(tot_c+beta*tot_k)/nb}

def at_dual_epoch(model,loader,opt,method,device,eps,alpha,steps,le,lc_w):
    model.train(); tc=te=tc2=0.; nb=len(loader)
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        xe=inner_pgd_evasion(model,x,eps,alpha,steps)
        xn=sample_negatives(x,y)
        xc2=inner_pgd_collision(model,x,xn,eps,alpha,steps)
        model.train(); opt.zero_grad()
        l1=compute_loss(method,model,model(x),y)
        l2=compute_loss(method,model,model(xe),y)
        l3=compute_loss(method,model,model(xc2),y)
        (l1+le*l2+lc_w*l3).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        if method=='HashNet': model.step_alpha(0.005)
        tc+=l1.item(); te+=l2.item(); tc2+=l3.item()
    return {'clean_loss':tc/nb,'ev_loss':te/nb,'col_loss':tc2/nb,
            'total_loss':(tc+le*te+lc_w*tc2)/nb}

print("✓ AT epoch functions defined")

# ── Cell 8.3: Full AT training for HashNet and CSQ ──────────────────────────
AT_METHODS  = ['HashNet','CSQ']
AT_VARIANTS = [
    ('Standard',  dict(eps=8/255,alpha=2/255,steps=7,lam=1.0)),
    ('TRADES',    dict(eps=8/255,alpha=2/255,steps=7,beta=6.0)),
    ('DualThreat',dict(eps=8/255,alpha=2/255,steps=7,le=0.5,lc_w=0.5)),
]

at_models = {}  # {(method,variant): model}

for method in AT_METHODS:
    at_models[method] = {}
    extra = dict(num_classes=10) if method in ('GreedyHash','CSQ') else {}

    for variant_name, hparams in AT_VARIANTS:
        ckpt = f'{AT_CKPT_DIR}/{method}_{variant_name}_best.pt'
        model = build_model(method, hash_bits=HASH_BITS, **extra)

        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt,map_location='cpu')['state_dict'])
            print(f"  ✓ Loaded {method}+{variant_name}")
        else:
            print(f"\n{'─'*50}\n  Training {method} + {variant_name}\n{'─'*50}")
            model=model.to(device)
            opt=torch.optim.Adam(model.parameters(),lr=LR_MAP[method],weight_decay=1e-4)
            sch=CosineAnnealingLR(opt,AT_EPOCHS,eta_min=LR_MAP[method]*0.01)
            best=float('inf')
            for ep in range(1,AT_EPOCHS+1):
                if variant_name=='Standard':
                    stats=at_standard_epoch(model,loaders['train'],opt,method,device,**hparams)
                elif variant_name=='TRADES':
                    stats=at_trades_epoch(model,loaders['train'],opt,method,device,**hparams)
                else:
                    stats=at_dual_epoch(model,loaders['train'],opt,method,device,**hparams)
                sch.step()
                if stats['total_loss']<best:
                    best=stats['total_loss']
                    torch.save({'state_dict':model.state_dict()},ckpt)
                if ep%10==0 or ep==1:
                    print(f"    ep {ep}/{AT_EPOCHS}  loss={stats['total_loss']:.4f}")

        at_models[method][variant_name] = model.to(device).eval()

print("\n✓ All AT models ready")

# ── Cell 8.4: Evaluate AT models ────────────────────────────────────────────
at_results={}
for method in AT_METHODS:
    at_results[method]={}
    for variant_name,_ in AT_VARIANTS:
        model=at_models[method][variant_name]
        res=eval_deep(model,method,loaders['query'],loaders['database'],device,EPS_LIST)
        at_results[method][variant_name]=res
        print(f"  {method}+{variant_name}: mAP={res['clean_mAP']:.4f}  "
              f"PGD_eps8 ASR={res.get('PGD_eps8',{}).get('asr_evasion',0):.3f}")

print("✓ AT evaluation done")

# ── Cell 9.1: Figure 4 — Robustness-utility scatter ─────────────────────────
VARIANT_COLORS={'No defense':'#546E7A','Standard':'#1565C0',
                'TRADES':'#E65100','DualThreat':'#B71C1C'}
VARIANT_MARKERS={'No defense':'X','Standard':'o','TRADES':'s','DualThreat':'^'}
VARIANT_SIZES={'No defense':200,'Standard':150,'TRADES':150,'DualThreat':150}

fig,axes=plt.subplots(1,2,figsize=(13,5.5))
for ax_i,method in enumerate(AT_METHODS):
    ax=axes[ax_i]
    # No defense baseline
    r0=all_results[method]
    ax.scatter(r0['clean_mAP'],r0.get('PGD_eps8',{}).get('asr_evasion',0),
               color=VARIANT_COLORS['No defense'],marker=VARIANT_MARKERS['No defense'],
               s=VARIANT_SIZES['No defense'],zorder=5,label='No defense')
    ax.annotate('No defense',(r0['clean_mAP'],r0.get('PGD_eps8',{}).get('asr_evasion',0)),
                textcoords='offset points',xytext=(8,-14),fontsize=9)
    # AT variants
    for vname,_ in AT_VARIANTS:
        r=at_results[method][vname]
        mv=r['clean_mAP']; av=r.get('PGD_eps8',{}).get('asr_evasion',0)
        ax.scatter(mv,av,color=VARIANT_COLORS[vname],marker=VARIANT_MARKERS[vname],
                   s=VARIANT_SIZES[vname],zorder=5,label=vname)
        ax.annotate(vname,(mv,av),textcoords='offset points',xytext=(8,4),fontsize=9)

    # Ideal region
    ax.fill_between([0.4,0.8],[0,0],[0.3,0.3],alpha=0.08,color='green',label='Ideal region')
    ax.set_xlabel('Clean mAP ↑ (higher = better)',fontsize=11)
    ax.set_ylabel('PGD-20 Evasion ASR ↓ (lower = robust)',fontsize=11)
    ax.set_title(f'{method} — Robustness-Utility Tradeoff',fontsize=12,fontweight='bold')
    ax.set_xlim(0.1,0.8); ax.set_ylim(-0.05,1.1); ax.grid(alpha=0.3)
    if ax_i==0: ax.legend(fontsize=9,loc='upper left')

plt.suptitle('Adversarial Training Defenses — Robustness vs Utility (ε=8/255, PGD-20)',
             fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig4_at_tradeoff_scatter.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig4_at_tradeoff_scatter.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 4 saved")

# ── Cell 9.2: Figure 5 — AT comparison bar chart ───────────────────────────
variants_plot=['No defense','Standard','TRADES','DualThreat']
bar_colors=[VARIANT_COLORS[v] for v in variants_plot]
x=np.arange(len(variants_plot)); w=0.35

fig,axes=plt.subplots(1,2,figsize=(14,5.5))
method_colors_bar={'HashNet':'#D32F2F','CSQ':'#F57C00'}

for ax,metric,ylabel,title_sfx,ylim in [
    (axes[0],'clean_mAP','Clean mAP','Clean Retrieval mAP',(0,0.75)),
    (axes[1],'pgd_asr','PGD-20 Evasion ASR (ε=8/255)','Adversarial ASR (lower=better)',(0,1.05)),
]:
    for mi,method in enumerate(AT_METHODS):
        vals=[]
        for v in variants_plot:
            if v=='No defense':
                r=all_results[method]
            else:
                r=at_results[method][v]
            if metric=='clean_mAP':
                vals.append(r['clean_mAP'])
            else:
                vals.append(r.get('PGD_eps8',{}).get('asr_evasion',0))
        offset=(mi-0.5)*w
        bars=ax.bar(x+offset,vals,w,label=method,
                    color=method_colors_bar[method],alpha=0.85,
                    edgecolor='black',linewidth=0.5)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{v:.2f}',ha='center',va='bottom',fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(variants_plot,rotation=15,ha='right')
    ax.set_ylabel(ylabel,fontsize=11); ax.set_title(title_sfx,fontsize=12,fontweight='bold')
    ax.set_ylim(*ylim); ax.legend(fontsize=10); ax.yaxis.grid(True,alpha=0.3); ax.set_axisbelow(True)

plt.suptitle('Adversarial Training: Defense Effectiveness (HashNet & CSQ)',
             fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig5_at_comparison_bars.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig5_at_comparison_bars.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 5 saved")

# ── Cell 10.1: Ablation experiments ────────────────────────────────────────
ablation_cfgs=[
    (1.0, 0.0, 'Evasion only'),
    (0.0, 1.0, 'Collision only'),
    (0.5, 0.5, 'Equal (default)'),
    (0.7, 0.3, 'Evasion-heavy'),
    (0.3, 0.7, 'Collision-heavy'),
]
ablation_results={}
method_abl='HashNet'

for le,lc_w,label in ablation_cfgs:
    ckpt=f'{AT_CKPT_DIR}/HashNet_ablation_{le}_{lc_w}.pt'
    model=build_model(method_abl,hash_bits=HASH_BITS)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt,map_location='cpu')['state_dict'])
    else:
        model=model.to(device)
        opt=torch.optim.Adam(model.parameters(),lr=LR_MAP[method_abl],weight_decay=1e-4)
        sch=CosineAnnealingLR(opt,max(AT_EPOCHS//2,10),eta_min=1e-5)
        best=float('inf')
        for ep in range(1,max(AT_EPOCHS//2,10)+1):
            s=at_dual_epoch(model,loaders['train'],opt,method_abl,device,
                             8/255,2/255,7,le,lc_w)
            sch.step()
            if s['total_loss']<best: best=s['total_loss']; torch.save({'state_dict':model.state_dict()},ckpt)
        print(f"  Trained: {label}")
    model=model.to(device).eval()
    r=eval_deep(model,method_abl,loaders['query'],loaders['database'],device,[8/255])
    ablation_results[label]={'le':le,'lc':lc_w,'mAP':r['clean_mAP'],
        'pgd_asr':r.get('PGD_eps8',{}).get('asr_evasion',0),
        'pgd_bfr':r.get('PGD_eps8',{}).get('bit_flip_rate',0)}
    print(f"  {label}: mAP={r['clean_mAP']:.4f}  ASR={r.get('PGD_eps8',{}).get('asr_evasion',0):.3f}")

print("✓ Ablation done")

# ── Cell 10.2: Figure 6 — Ablation figure ───────────────────────────────────
labels=[k for k in ablation_results]
maps=[ablation_results[k]['mAP']  for k in labels]
asrs=[ablation_results[k]['pgd_asr'] for k in labels]
les =[ablation_results[k]['le']  for k in labels]
lcs =[ablation_results[k]['lc']  for k in labels]

fig,axes=plt.subplots(1,2,figsize=(13,5))
cmap=plt.cm.RdYlGn_r
ax=axes[0]
sc=ax.scatter(maps,asrs,c=les,cmap=cmap,s=200,edgecolors='black',linewidths=1,zorder=5)
for i,lbl in enumerate(labels):
    ax.annotate(lbl,(maps[i],asrs[i]),textcoords='offset points',xytext=(6,4),fontsize=9)
cb=plt.colorbar(sc,ax=ax); cb.set_label('λ_e (evasion weight)',fontsize=10)
ax.set_xlabel('Clean mAP ↑',fontsize=11); ax.set_ylabel('PGD-20 ASR ↓',fontsize=11)
ax.set_title('Dual-Threat AT Ablation — mAP vs ASR',fontsize=12,fontweight='bold')
ax.grid(alpha=0.3)

ax2=axes[1]; x_=np.arange(len(labels)); w_=0.35
b1=ax2.bar(x_-w_/2,maps, w_,label='mAP',    color='#1565C0',alpha=0.85,edgecolor='black',lw=0.5)
b2=ax2.bar(x_+w_/2,asrs, w_,label='PGD ASR',color='#B71C1C',alpha=0.85,edgecolor='black',lw=0.5)
for b,v in list(zip(b1,maps))+list(zip(b2,asrs)):
    ax2.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,f'{v:.2f}',
             ha='center',va='bottom',fontsize=8.5)
ax2.set_xticks(x_); ax2.set_xticklabels(labels,rotation=20,ha='right',fontsize=9)
ax2.set_ylabel('Score',fontsize=11); ax2.legend(fontsize=10)
ax2.set_title('Effect of λ_e / λ_c Weighting on HashNet',fontsize=12,fontweight='bold')
ax2.yaxis.grid(True,alpha=0.3); ax2.set_axisbelow(True)

plt.suptitle('Dual-Threat AT Ablation: Evasion vs Collision Loss Weight',fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig6_dtat_ablation.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig6_dtat_ablation.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 6 saved")

# ── Cell 11.1: Statistical utilities ────────────────────────────────────────
from scipy import stats as scipy_stats
from scipy.special import ndtri as phi_inv
import warnings; warnings.filterwarnings('ignore')

ALPHA_GLOBAL = 0.001

def clopper_pearson_lower(count, n, alpha):
    count=np.asarray(count,dtype=np.float64)
    return np.where(count==0, 0.0, scipy_stats.beta.ppf(alpha, count, n-count+1))

def per_bit_radius(p_lower, sigma):
    return np.where(p_lower>0.5, sigma*phi_inv(p_lower), -1.0)

@torch.no_grad()
def estimate_bit_probs(model, x, sigma, n_samples, noise_batch=500, device='cuda'):
    model.eval(); k=model.hash_bits; counts=np.zeros(k,dtype=np.int64)
    xd=x.to(device); n_done=0
    while n_done<n_samples:
        bs=min(noise_batch,n_samples-n_done)
        noise=torch.randn(bs,*xd.shape,device=device)*sigma
        u=model.backbone((xd.unsqueeze(0)+noise).clamp(0,1))
        counts+=(u>0).cpu().numpy().sum(0).astype(np.int64)
        n_done+=bs
    return counts

def certify_image(model, x, sigma, n_samples, alpha=ALPHA_GLOBAL, hamming_ts=None, device='cuda'):
    k=model.hash_bits
    if hamming_ts is None: hamming_ts=list(range(0,k//4+1))
    alpha_b=alpha/k
    counts=estimate_bit_probs(model,x,sigma,n_samples,device=device)
    p_lower=clopper_pearson_lower(counts,n_samples,alpha_b)
    radii=per_bit_radius(p_lower,sigma)
    p_hat=counts/n_samples
    h_smooth=np.sign(2*p_hat-1).astype(np.int8); h_smooth[h_smooth==0]=1
    with torch.no_grad():
        h_clean=model.get_hash(x.unsqueeze(0).to(device))[0].cpu().numpy().astype(np.int8)
    r_union=float(radii.min()) if np.all(radii>0) else -1.0
    radii_desc=np.sort(radii)[::-1]
    r_hamming={}
    for t in hamming_ts:
        r_hamming[t]=float(radii_desc[t]) if t<k and radii_desc[t]>0 else -1.0
    return {'hash_clean':h_clean,'hash_smooth':h_smooth,
            'consistent':bool(np.all(h_clean==h_smooth)),
            'p_lower':p_lower,'radii':radii,'r_union':r_union,
            'r_hamming':r_hamming,'n_cert_bits':int((radii>0).sum())}

print("✓ Certification functions defined")

# ── Cell 11.2: Dataset-level certification ──────────────────────────────────
def certify_dataset(model, loader, sigma, n_samples, hamming_ts, device,
                     max_images=None, verbose=True):
    model.eval(); results=[]; n=0; t0=time.time()
    for xb,_ in loader:
        for i in range(xb.shape[0]):
            if max_images and n>=max_images: break
            results.append(certify_image(model,xb[i],sigma,n_samples,
                                          hamming_ts=hamming_ts,device=device))
            n+=1
            if verbose and n%50==0:
                cf=np.mean([r['r_union']>0 for r in results])
                acr=np.mean([r['r_union'] for r in results if r['r_union']>0] or [0])
                rate=n/(time.time()-t0)
                print(f"  [{n:4d}] cert={cf:.3f} ACR={acr:.4f} {rate:.1f}img/s")
        if max_images and n>=max_images: break
    r_unions=np.array([r['r_union'] for r in results])
    cert=(r_unions>0)
    acr_t={}; cft={}
    for t in hamming_ts:
        rt=np.array([r['r_hamming'][t] for r in results])
        ct=(rt>0); acr_t[t]=float(rt[ct].mean()) if ct.any() else 0.
        cft[t]=float(ct.mean())
    return {'sigma':sigma,'n':len(results),
            'acr_union':float(r_unions[cert].mean()) if cert.any() else 0.,
            'cert_frac':float(cert.mean()),
            'consist_frac':float(np.mean([r['consistent'] for r in results])),
            'avg_cert_bits':float(np.mean([r['n_cert_bits'] for r in results])),
            'acr_hamming':acr_t,'cert_frac_hamming':cft,
            'r_union_arr':r_unions,'per_image':results}

print("✓ Dataset certification ready")

# ── Cell 11.3: Run full certification (all methods × all σ) ─────────────────
# NOTE: With N=10000 and 1000 images this takes ~1.5h per method per sigma.
# Set N_CERT=500 in Cell 0.3 for a quick preview.

MAX_IMGS = None  # set to 100 for quick test; None = all 1000 query images
cert_results={}

for method,model in trained_models.items():
    print(f"\n{'='*50}\n  Certifying: {method}\n{'='*50}")
    cert_results[method]={}
    for sigma in SIGMA_LIST:
        print(f"  σ={sigma:.2f}  N={N_CERT}...")
        r=certify_dataset(model,loaders['query'],sigma,N_CERT,HAMMING_TS,
                           device,max_images=MAX_IMGS,verbose=True)
        cert_results[method][sigma]=r
        np.save(f'{CERT_DIR}/{method}_sigma{sigma:.2f}.npy',
                {'acr_union':r['acr_union'],'cert_frac':r['cert_frac'],
                 'acr_hamming':r['acr_hamming'],'r_union_arr':r['r_union_arr']},
                allow_pickle=True)
        print(f"  → ACR={r['acr_union']:.4f}  cert={r['cert_frac']:.3f}  consist={r['consist_frac']:.3f}")

print("\n✓ Full certification complete")

# ── Cell 12.1: Figure 7 — ACR vs σ (union bound) ───────────────────────────
fig,axes=plt.subplots(1,2,figsize=(13,5))
for method,sigma_res in cert_results.items():
    acr_v=[sigma_res[s]['acr_union']  for s in SIGMA_LIST if s in sigma_res]
    cf_v =[sigma_res[s]['cert_frac']  for s in SIGMA_LIST if s in sigma_res]
    c=METHOD_COLORS.get(method,'gray')
    axes[0].plot(SIGMA_LIST,acr_v,'o-',color=c,label=method,lw=2,ms=7)
    axes[1].plot(SIGMA_LIST,cf_v, 's-',color=c,label=method,lw=2,ms=7)

for ax,ylabel,title in [
    (axes[0],'ACR — Avg Certified Radius (ℓ₂)','Union-Bound ACR vs Noise Level σ'),
    (axes[1],'Certified Fraction','Certified Fraction vs Noise Level σ'),
]:
    ax.set_xlabel('Noise level σ',fontsize=11); ax.set_ylabel(ylabel,fontsize=11)
    ax.set_title(title,fontsize=12,fontweight='bold'); ax.legend(fontsize=9); ax.grid(alpha=0.3)
axes[1].set_ylim(0,1.05)
plt.suptitle('Certified Robustness via Randomized Smoothing (Union Bound, N=10,000)',
             fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig7_cert_acr_vs_sigma.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig7_cert_acr_vs_sigma.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 7 saved")

# ── Cell 12.2: Figure 8 — Hamming-ball ACR vs tolerance t ────────────────
# This is the primary novel theoretical contribution figure.
SIGMA_PLOT=0.25
fig,axes=plt.subplots(1,2,figsize=(13,5))

for method,sigma_res in cert_results.items():
    if SIGMA_PLOT not in sigma_res: continue
    r=sigma_res[SIGMA_PLOT]; c=METHOD_COLORS.get(method,'gray')
    acr_t=[r['acr_hamming'].get(t,0) for t in HAMMING_TS]
    cf_t =[r['cert_frac_hamming'].get(t,0) for t in HAMMING_TS]
    axes[0].plot(HAMMING_TS,acr_t,'o-',color=c,label=method,lw=2,ms=6)
    axes[1].plot(HAMMING_TS,cf_t, 's-',color=c,label=method,lw=2,ms=6)

for ax in axes:
    ax.axvline(0,color='black',ls=':',alpha=0.5,lw=1)
    ax.text(0.2,ax.get_ylim()[1]*0.97,'Union
Bound',fontsize=8,color='gray',style='italic')
    ax.grid(alpha=0.3)

axes[0].set_xlabel('Hamming tolerance t (bits)',fontsize=11)
axes[0].set_ylabel('ACR_t — Avg Certified Radius',fontsize=11)
axes[0].set_title(f'Hamming-Ball ACR vs Tolerance  (σ={SIGMA_PLOT})',fontsize=12,fontweight='bold')
axes[0].legend(fontsize=9)

axes[1].set_xlabel('Hamming tolerance t (bits)',fontsize=11)
axes[1].set_ylabel('Certified Fraction',fontsize=11)
axes[1].set_title(f'Certified Fraction vs Tolerance  (σ={SIGMA_PLOT})',fontsize=12,fontweight='bold')
axes[1].set_ylim(0,1.05); axes[1].legend(fontsize=9)

plt.suptitle('Hamming-Ball Certification: Radius Grows with Retrieval Tolerance [Novel]',
             fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig8_hamming_ball_cert.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig8_hamming_ball_cert.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 8 saved")

# ── Cell 12.3: Figure 9 — Certified radius histograms ──────────────────────
SIGMA_PLOT=0.25
n_m=len(cert_results)
ncols=3; nrows=(n_m+ncols-1)//ncols
fig,axes=plt.subplots(nrows,ncols,figsize=(15,4.5*nrows))
axes=axes.flatten()

for idx,(method,sigma_res) in enumerate(cert_results.items()):
    ax=axes[idx]
    if SIGMA_PLOT not in sigma_res: ax.set_visible(False); continue
    r=sigma_res[SIGMA_PLOT]; ra=r['r_union_arr']
    cert_r=ra[ra>0]; abstain=int((ra<=0).sum())
    ax.hist(cert_r,bins=40,color=METHOD_COLORS.get(method,'steelblue'),
            edgecolor='white',alpha=0.85,linewidth=0.4)
    if len(cert_r)>0:
        ax.axvline(cert_r.mean(),color='crimson',ls='--',lw=2,label=f'ACR={cert_r.mean():.4f}')
    ax.set_title(f'{method}  |  Certified: {len(cert_r)}/{len(ra)} ({len(cert_r)/len(ra)*100:.0f}%)',
                 fontsize=10,fontweight='bold')
    ax.set_xlabel('Certified radius r (ℓ₂)',fontsize=9)
    ax.set_ylabel('Count',fontsize=9); ax.legend(fontsize=9); ax.grid(alpha=0.3)

for i in range(n_m,len(axes)): axes[i].set_visible(False)
plt.suptitle(f'Per-Image Certified Radius Distribution  (σ={SIGMA_PLOT}, Union Bound, N={N_CERT})',
             fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig9_cert_histograms.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig9_cert_histograms.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 9 saved")

# ── Cell 12.4: Figure 10 — Per-bit certifiability analysis ─────────────────
METHOD_PLOT='HashNet'; SIGMA_PLOT=0.25

if METHOD_PLOT in cert_results and SIGMA_PLOT in cert_results[METHOD_PLOT]:
    r=cert_results[METHOD_PLOT][SIGMA_PLOT]
    all_pl=np.stack([x['p_lower'] for x in r['per_image']])
    all_rd=np.stack([x['radii']   for x in r['per_image']])
    mean_pl=all_pl.mean(0)
    mean_rd_ma=np.where(all_rd>0,all_rd,np.nan)
    mean_bit_acr=np.nanmean(mean_rd_ma,axis=0)
    sort_idx=np.argsort(mean_bit_acr)[::-1]
    bit_idx=np.arange(HASH_BITS)

    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(14,7))
    ax1.bar(bit_idx,mean_pl[sort_idx],color='#1565C0',edgecolor='white',alpha=0.8)
    ax1.axhline(0.5,color='crimson',ls='--',lw=2,label='p=0.5 (boundary)')
    ax1.fill_between([-0.5,HASH_BITS-0.5],[0.5,0.5],[1,1],alpha=0.07,color='green',label='Certified region')
    ax1.set_xlabel('Bit index (sorted by certifiability)',fontsize=11)
    ax1.set_ylabel('Mean p̂ᵢ lower bound',fontsize=11)
    ax1.set_title(f'{METHOD_PLOT} — Per-Bit Confidence Under Smoothing  (σ={SIGMA_PLOT})',
                  fontsize=12,fontweight='bold')
    ax1.set_ylim(0,1.05); ax1.legend(fontsize=10); ax1.grid(alpha=0.3)

    ax2.bar(bit_idx,mean_bit_acr[sort_idx],color='#2E7D32',edgecolor='white',alpha=0.8)
    ax2.set_xlabel('Bit index (sorted by certifiability)',fontsize=11)
    ax2.set_ylabel('Mean per-bit certified radius',fontsize=11)
    ax2.set_title(f'{METHOD_PLOT} — Per-Bit ACR  (σ={SIGMA_PLOT})',fontsize=12,fontweight='bold')
    ax2.grid(alpha=0.3)

    n_cert_bits=(mean_pl>0.5).sum()
    print(f"{METHOD_PLOT}: {n_cert_bits}/{HASH_BITS} bits certifiable  |  "
          f"Best bit ACR={mean_bit_acr[sort_idx[0]]:.4f}")
    plt.suptitle('Per-Bit Certifiability — Identifies Boundary-Proximity Pattern',
                 fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/fig10_per_bit_analysis.pdf',bbox_inches='tight')
    plt.savefig(f'{FIG_DIR}/fig10_per_bit_analysis.png',bbox_inches='tight',dpi=300)
    plt.show(); print("✓ Figure 10 saved")

# ── Cell 13.1: Certify AT-trained models ────────────────────────────────────
SIGMA_CMP=0.25
at_cert={}
for method in AT_METHODS:
    at_cert[method]={}
    for vname,_ in AT_VARIANTS:
        model=at_models[method][vname]
        print(f"  Certifying {method}+{vname} σ={SIGMA_CMP} N={N_CERT}...")
        r=certify_dataset(model,loaders['query'],SIGMA_CMP,N_CERT,HAMMING_TS,
                           device,max_images=MAX_IMGS,verbose=False)
        at_cert[method][vname]=r
        print(f"    ACR={r['acr_union']:.4f}  cert_frac={r['cert_frac']:.3f}")
print("✓ AT certification done")

# ── Cell 13.2: Figure 11 — AT vs Clean certified radius ──────────────────
fig,axes=plt.subplots(1,2,figsize=(13,5.5))
variants_cert=['No defense','Standard','TRADES','DualThreat']
bar_c=[VARIANT_COLORS[v] for v in variants_cert]

for ax_i,method in enumerate(AT_METHODS):
    ax=axes[ax_i]
    acr_vals=[]; cf_vals=[]
    for v in variants_cert:
        if v=='No defense':
            r=cert_results[method][SIGMA_CMP]
        else:
            r=at_cert[method].get(v,{'acr_union':0,'cert_frac':0})
        acr_vals.append(r['acr_union']); cf_vals.append(r['cert_frac'])
    x_=np.arange(len(variants_cert)); w_=0.35
    b1=ax.bar(x_-w_/2,acr_vals,w_,label='ACR',  color='#1565C0',alpha=0.85,edgecolor='black',lw=0.5)
    b2=ax.bar(x_+w_/2,cf_vals, w_,label='Cert%', color='#2E7D32',alpha=0.85,edgecolor='black',lw=0.5)
    for b,v in list(zip(b1,acr_vals))+list(zip(b2,cf_vals)):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.003,f'{v:.3f}',
                ha='center',va='bottom',fontsize=8)
    ax.set_xticks(x_); ax.set_xticklabels(variants_cert,rotation=15,ha='right')
    ax.set_ylabel(f'Value  (σ={SIGMA_CMP})',fontsize=11)
    ax.set_title(f'{method}: Clean vs AT — Certified Radius',fontsize=12,fontweight='bold')
    ax.legend(fontsize=10); ax.yaxis.grid(True,alpha=0.3); ax.set_axisbelow(True)

plt.suptitle('Does Adversarial Training Improve Certified Robustness? (σ=0.25, Union Bound)',
             fontsize=13,fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig11_cert_at_comparison.pdf',bbox_inches='tight')
plt.savefig(f'{FIG_DIR}/fig11_cert_at_comparison.png',bbox_inches='tight',dpi=300)
plt.show(); print("✓ Figure 11 saved")

# ── Cell 14.1: Print full paper tables ──────────────────────────────────────
import pandas as pd
pd.set_option('display.max_columns',20,'display.width',200,'display.float_format','{:.4f}'.format)

# ── Table 1: Main benchmark ───────────────────────────────────────────────────
print("="*80)
print("TABLE 1: Vulnerability Benchmark (ε=8/255, 50 epochs)")
print("="*80)
rows=[]
for method in ['pHash','dHash','DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']:
    if method not in all_results: continue
    r=all_results[method]
    rows.append({
        'Method':method,
        'mAP':r['clean_mAP'],
        'FGSM BFR':r.get('FGSM_eps8',{}).get('bit_flip_rate',float('nan')),
        'FGSM ASR':r.get('FGSM_eps8',{}).get('asr_evasion',float('nan')),
        'PGD BFR': r.get('PGD_eps8', {}).get('bit_flip_rate',float('nan')),
        'PGD ASR': r.get('PGD_eps8', {}).get('asr_evasion',float('nan')),
    })
df1=pd.DataFrame(rows).set_index('Method')
print(df1.to_string()); print()

# ── Table 2: AT comparison ────────────────────────────────────────────────────
print("="*80)
print("TABLE 2: AT Defense Comparison (ε=8/255)")
print("="*80)
rows2=[]
for method in AT_METHODS:
    r0=all_results[method]
    rows2.append({'Method':method,'Defense':'No defense','mAP':r0['clean_mAP'],
        'FGSM ASR':r0.get('FGSM_eps8',{}).get('asr_evasion',float('nan')),
        'PGD ASR':r0.get('PGD_eps8',{}).get('asr_evasion',float('nan')),
        'PGD BFR':r0.get('PGD_eps8',{}).get('bit_flip_rate',float('nan'))})
    for vname,_ in AT_VARIANTS:
        r=at_results[method][vname]
        rows2.append({'Method':method,'Defense':vname,'mAP':r['clean_mAP'],
            'FGSM ASR':r.get('FGSM_eps8',{}).get('asr_evasion',float('nan')),
            'PGD ASR':r.get('PGD_eps8',{}).get('asr_evasion',float('nan')),
            'PGD BFR':r.get('PGD_eps8',{}).get('bit_flip_rate',float('nan'))})
df2=pd.DataFrame(rows2).set_index(['Method','Defense'])
print(df2.to_string()); print()

# ── Table 3: Certification summary ───────────────────────────────────────────
print("="*80)
print("TABLE 3: Certified Robustness Summary (σ=0.25, N=10,000)")
print("="*80)
rows3=[]
for method,sres in cert_results.items():
    if 0.25 not in sres: continue
    r=sres[0.25]
    rows3.append({'Method':method,'ACR (union)':r['acr_union'],'Cert%':r['cert_frac']*100,
        'Consistent%':r['consist_frac']*100,'Avg cert bits':r['avg_cert_bits'],
        'ACR (t=2)':r['acr_hamming'].get(2,0),'ACR (t=4)':r['acr_hamming'].get(4,0)})
df3=pd.DataFrame(rows3).set_index('Method')
print(df3.to_string())

print("\n✓ All paper tables printed above")

# ── Cell 14.2: Save all results to CSV ──────────────────────────────────────
df1.to_csv(f'{FIG_DIR}/table1_benchmark.csv')
df2.to_csv(f'{FIG_DIR}/table2_at_comparison.csv')
df3.to_csv(f'{FIG_DIR}/table3_certification.csv')

# Collision results
coll_rows=[]
for method,r in collision_results.items():
    row={'Method':method}; row.update(r); coll_rows.append(row)
pd.DataFrame(coll_rows).set_index('Method').to_csv(f'{FIG_DIR}/table_collision.csv')

print("✓ All tables saved to CSVs")

# ── Cell 15.1: List all saved figures ───────────────────────────────────────
import glob

figs = sorted(glob.glob(f'{FIG_DIR}/*.png'))
csvs = sorted(glob.glob(f'{FIG_DIR}/*.csv'))

print(f"\n{'='*60}")
print(f"  All outputs saved to: {FIG_DIR}/")
print(f"{'='*60}")
print(f"\n  FIGURES ({len(figs)} PNG + PDF pairs):")
for f in figs: print(f"    {os.path.basename(f)}")
print(f"\n  TABLES ({len(csvs)} CSV files):")
for f in csvs: print(f"    {os.path.basename(f)}")

print(f"\n  CHECKPOINTS:")
for f in sorted(glob.glob(f'{CKPT_DIR}/*.pt')+glob.glob(f'{AT_CKPT_DIR}/*.pt')):
    print(f"    {f}")

print(f"\n{'='*60}")
print("  FIGURE → PAPER SECTION MAPPING")
print("{'='*60}")
mapping = [
    ("fig1_benchmark_overview",   "Table 1 + Section 4 overview"),
    ("fig2_vulnerability_curves", "Section 4 — vulnerability analysis"),
    ("fig3_adversarial_examples", "Section 4 — qualitative illustration"),
    ("fig4_at_tradeoff_scatter",  "Section 5 — AT robustness-utility tradeoff"),
    ("fig5_at_comparison_bars",   "Section 5 — AT defense comparison"),
    ("fig6_dtat_ablation",        "Section 5 — DT-AT ablation (Table 3)"),
    ("fig7_cert_acr_vs_sigma",    "Section 6 — certified radius overview"),
    ("fig8_hamming_ball_cert",    "Section 6 — PRIMARY NOVEL FIGURE"),
    ("fig9_cert_histograms",      "Section 6 — per-image distribution"),
    ("fig10_per_bit_analysis",    "Section 6 — boundary geometry analysis"),
    ("fig11_cert_at_comparison",  "Section 6 — AT improves certification"),
]
for fig_name, desc in mapping:
    print(f"  {fig_name:<35} → {desc}")

print("\n✓ Notebook complete. All figures ready for paper.")
