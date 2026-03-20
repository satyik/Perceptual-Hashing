import torch
import numpy as np
from attacks import fgsm_evasion, pgd_evasion, pgd_collision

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

def eval_deep(model, method, q_loader, db_loader, device, eps_list, pgd_steps=20):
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
            xp=pgd_evasion(model,x,eps,steps=pgd_steps,method=method)
            with torch.no_grad(): hp=model.get_hash(xp).cpu()
            bfr_p.append(bit_flip_rate(hc,hp)); asr_p.append(asr_evasion(hc,hp))
        res[f'FGSM_{tag}']={'bit_flip_rate':float(np.mean(bfr_f)),'asr_evasion':float(np.mean(asr_f))}
        res[f'PGD_{tag}'] ={'bit_flip_rate':float(np.mean(bfr_p)),'asr_evasion':float(np.mean(asr_p))}
    return res

def eval_collision(model, method, q_loader, device, eps_list):
    model.eval(); res={}
    for eps in eps_list:
        tag=f'eps{int(eps*255)}'; asr_list=[]
        for x,y in q_loader:
            x,y=x.to(device),y.to(device)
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
