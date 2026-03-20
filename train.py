import torch
import os
from torch.optim.lr_scheduler import CosineAnnealingLR
from losses import compute_loss
from attacks import _freeze, _unfreeze, inner_pgd_evasion, inner_pgd_collision, sample_negatives, get_emb
import config

def train_model(model, loader, method, epochs, device, ckpt_dir, verbose=True):
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=config.LR_MAP[method], weight_decay=1e-4)
    sch   = CosineAnnealingLR(opt, T_max=epochs, eta_min=config.LR_MAP[method]*0.01)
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
