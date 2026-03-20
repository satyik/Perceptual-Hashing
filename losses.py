import torch
import torch.nn.functional as F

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
