import torch
import torch.nn.functional as F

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
