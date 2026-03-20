import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.fft import dct
from PIL import Image
from torchvision.models import resnet18 as _resnet18
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

import config
from dataset import CIFAR_MEAN, CIFAR_STD
from evaluation import mean_average_precision, bit_flip_rate, asr_evasion

_CMEAN = np.array(CIFAR_MEAN, dtype=np.float32)
_CSTD  = np.array(CIFAR_STD, dtype=np.float32)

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
    ds  = torchvision.datasets.CIFAR10(config.DATA_ROOT,True,download=True,transform=tfm)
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
            xp = x.clone(); xorig=x.clone()
            for _ in range(10):
                xp=xp.to(device).detach().requires_grad_(True)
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
