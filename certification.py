import torch
import numpy as np
import time
from scipy import stats as scipy_stats
from scipy.special import ndtri as phi_inv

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
