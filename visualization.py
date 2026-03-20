import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torchvision.utils as vutils
import torch
import numpy as np

import config
from dataset import CIFAR_MEAN, CIFAR_STD
from evaluation import bit_flip_rate, asr_evasion
from attacks import fgsm_evasion, pgd_evasion

plt.rcParams.update({'font.size':11,'figure.dpi':150,'axes.spines.top':False, 'axes.spines.right':False})

METHOD_ORDER   = ['pHash','dHash','DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']
METHOD_COLORS  = {'pHash':'#90A4AE','dHash':'#78909C', 'DSH':'#42A5F5','DPSH':'#1E88E5','HashNet':'#D32F2F', 'DHN':'#7B1FA2','GreedyHash':'#388E3C','CSQ':'#F57C00'}
VARIANT_COLORS = {'No defense':'#546E7A','Standard':'#1565C0', 'TRADES':'#E65100','DualThreat':'#B71C1C'}
VARIANT_MARKERS = {'No defense':'X','Standard':'o','TRADES':'s','DualThreat':'^'}
VARIANT_SIZES   = {'No defense':200,'Standard':150,'TRADES':150,'DualThreat':150}

CMEAN_T = torch.tensor(CIFAR_MEAN).view(3,1,1)
CSTD_T  = torch.tensor(CIFAR_STD ).view(3,1,1)
def unnorm(x): return (x.cpu()*CSTD_T+CMEAN_T).clamp(0,1)

def get_val(d, key, subkey):
    return d.get(key,{}).get(subkey,0) if isinstance(d.get(key),dict) else 0

def plot_fig1_benchmark(all_results, fig_dir):
    methods   = [m for m in METHOD_ORDER if m in all_results]
    maps      = [all_results[m]['clean_mAP'] for m in methods]
    fgsm_asr8 = [get_val(all_results[m],'FGSM_eps8','asr_evasion') for m in methods]
    pgd_bfr8  = [get_val(all_results[m],'PGD_eps8', 'bit_flip_rate') for m in methods]

    fig, axes = plt.subplots(1,3,figsize=(16,5))
    colors = [METHOD_COLORS.get(m, 'gray') for m in methods]

    scenarios = [
        (maps, 'Clean mAP @ Hamming <= 2', 'mAP', (0,0.75)),
        (fgsm_asr8, 'FGSM Evasion ASR (eps=8/255)', 'Attack Success Rate', (0,1.05)),
        (pgd_bfr8, 'PGD-20 Bit Flip Rate (eps=8/255)', 'Bit Flip Rate', (0,0.7))
    ]

    for ax, (vals, title, ylabel, ylim) in zip(axes, scenarios):
        bars = ax.bar(methods, vals, color=colors, edgecolor='white', linewidth=0.5, width=0.65)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_ylim(*ylim)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha='right', fontsize=10)
        ax.yaxis.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

    legend_patches = [mpatches.Patch(color='gray',alpha=0.4,label='Classical'), mpatches.Patch(color='blue',alpha=0.3,label='Deep CNN')]
    axes[0].legend(handles=legend_patches,fontsize=9,loc='upper left')
    plt.suptitle('Vulnerability Benchmark — CIFAR-10, k=32',fontsize=14,fontweight='bold',y=1.02)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig1_benchmark_overview.png', bbox_inches='tight', dpi=300)
    plt.close()

def plot_fig2_vulnerability_curves(trained_models, loaders, device, fig_dir):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    eps_sweep = [1/255, 2/255, 4/255, 8/255, 16/255]
    eps_labels = ['1/255','2/255','4/255','8/255','16/255']

    for idx, (method, model) in enumerate(trained_models.items()):
        ax = axes[idx]
        bfr_c, asr_c = [], []
        model.eval()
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
        ax.set_xlabel('\u03b5', fontsize=10)
        ax.tick_params(axis='x', rotation=30)
        ax.yaxis.label.set_color('royalblue'); ax2.yaxis.label.set_color('crimson')
        ax.grid(alpha=0.3)
        lines = [plt.Line2D([0],[0],color='royalblue',lw=2,label='BFR'),
                 plt.Line2D([0],[0],color='crimson',lw=2,ls='--',label='ASR')]
        ax.legend(handles=lines, fontsize=8, loc='upper left')

    for i in range(len(trained_models), len(axes)): axes[i].set_visible(False)
    plt.suptitle('Vulnerability Curves: Bit Flip Rate & Evasion ASR vs Perturbation Budget', fontsize=14,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig2_vulnerability_curves.png',bbox_inches='tight',dpi=300)
    plt.close()

def plot_fig3_adversarial_examples(model_vis, loaders, device, fig_dir):
    x_batch, y_batch = next(iter(loaders['query']))
    x_show = x_batch[:8].to(device)

    x_fgsm = fgsm_evasion(model_vis, x_show, 8/255)
    x_pgd  = pgd_evasion(model_vis,  x_show, 8/255, steps=20)
    pert   = (x_pgd - x_show).abs()*10

    rows   = [unnorm(x_show), unnorm(x_fgsm), unnorm(x_pgd), unnorm(pert)]
    labels = ['Clean','FGSM (\u03b5=8/255)','PGD-20 (\u03b5=8/255)','Perturbation \u00d710']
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
    plt.savefig(f'{fig_dir}/fig3_adversarial_examples.png',bbox_inches='tight',dpi=300)
    plt.close()

def plot_fig4_at_tradeoff(at_methods, at_variants, all_results, at_results, fig_dir):
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    for ax_i,method in enumerate(at_methods):
        ax=axes[ax_i]
        r0=all_results[method]
        ax.scatter(r0['clean_mAP'],r0.get('PGD_eps8',{}).get('asr_evasion',0),
                   color=VARIANT_COLORS['No defense'],marker=VARIANT_MARKERS['No defense'],
                   s=VARIANT_SIZES['No defense'],zorder=5,label='No defense')
        ax.annotate('No defense',(r0['clean_mAP'],r0.get('PGD_eps8',{}).get('asr_evasion',0)),
                    textcoords='offset points',xytext=(8,-14),fontsize=9)
        for vname,_ in at_variants:
            if vname in at_results[method]:
                r=at_results[method][vname]
                mv=r['clean_mAP']; av=r.get('PGD_eps8',{}).get('asr_evasion',0)
                ax.scatter(mv,av,color=VARIANT_COLORS[vname],marker=VARIANT_MARKERS[vname],
                           s=VARIANT_SIZES[vname],zorder=5,label=vname)
                ax.annotate(vname,(mv,av),textcoords='offset points',xytext=(8,4),fontsize=9)

        ax.fill_between([0.4,0.8],[0,0],[0.3,0.3],alpha=0.08,color='green',label='Ideal region')
        ax.set_xlabel('Clean mAP \u2191 (higher = better)',fontsize=11)
        ax.set_ylabel('PGD-20 Evasion ASR \u2193 (lower = robust)',fontsize=11)
        ax.set_title(f'{method} — Robustness-Utility Tradeoff',fontsize=12,fontweight='bold')
        ax.set_xlim(0.1,0.8); ax.set_ylim(-0.05,1.1); ax.grid(alpha=0.3)
        if ax_i==0: ax.legend(fontsize=9,loc='upper left')

    plt.suptitle('Adversarial Training Defenses — Robustness vs Utility (eps=8/255, PGD-20)', fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig4_at_tradeoff_scatter.png', bbox_inches='tight', dpi=300)
    plt.close()

def plot_fig5_at_comparison(at_methods, variants_plot, all_results, at_results, fig_dir):
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    method_colors_bar={'HashNet':'#D32F2F','CSQ':'#F57C00'}
    x=np.arange(len(variants_plot)); w=0.35

    scenarios = [
        (axes[0],'clean_mAP','Clean mAP','Clean Retrieval mAP',(0,0.75)),
        (axes[1],'pgd_asr','PGD-20 Evasion ASR (eps=8/255)','Adversarial ASR (lower=better)',(0,1.05))
    ]
    for ax,metric,ylabel,title_sfx,ylim in scenarios:
        for mi,method in enumerate(at_methods):
            vals=[]
            for v in variants_plot:
                r = all_results[method] if v=='No defense' else at_results[method].get(v, {})
                vals.append(r.get('clean_mAP', 0) if metric=='clean_mAP' else r.get('PGD_eps8',{}).get('asr_evasion',0))
            offset=(mi-0.5)*w
            bars=ax.bar(x+offset,vals,w,label=method, color=method_colors_bar.get(method,'gray'),alpha=0.85, edgecolor='black',linewidth=0.5)
            for bar,v in zip(bars,vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, f'{v:.2f}',ha='center',va='bottom',fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels(variants_plot,rotation=15,ha='right')
        ax.set_ylabel(ylabel,fontsize=11); ax.set_title(title_sfx,fontsize=12,fontweight='bold')
        ax.set_ylim(*ylim); ax.legend(fontsize=10); ax.yaxis.grid(True,alpha=0.3); ax.set_axisbelow(True)

    plt.suptitle('Adversarial Training: Defense Effectiveness (HashNet & CSQ)', fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig5_at_comparison_bars.png', bbox_inches='tight', dpi=300)
    plt.close()

def plot_fig6_dtat_ablation(ablation_results, fig_dir):
    labels=[k for k in ablation_results]
    maps=[ablation_results[k]['mAP']  for k in labels]
    asrs=[ablation_results[k]['pgd_asr'] for k in labels]
    les =[ablation_results[k]['le']  for k in labels]
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    cmap=plt.cm.RdYlGn_r; ax=axes[0]
    sc=ax.scatter(maps,asrs,c=les,cmap=cmap,s=200,edgecolors='black',linewidths=1,zorder=5)
    for i,lbl in enumerate(labels):
        ax.annotate(lbl,(maps[i],asrs[i]),textcoords='offset points',xytext=(6,4),fontsize=9)
    cb=plt.colorbar(sc,ax=ax); cb.set_label('\u03bb_e (evasion weight)',fontsize=10)
    ax.set_xlabel('Clean mAP \u2191',fontsize=11); ax.set_ylabel('PGD-20 ASR \u2193',fontsize=11)
    ax.set_title('Dual-Threat AT Ablation — mAP vs ASR',fontsize=12,fontweight='bold')
    ax.grid(alpha=0.3)

    ax2=axes[1]; x_=np.arange(len(labels)); w_=0.35
    b1=ax2.bar(x_-w_/2,maps, w_,label='mAP',    color='#1565C0',alpha=0.85,edgecolor='black',lw=0.5)
    b2=ax2.bar(x_+w_/2,asrs, w_,label='PGD ASR',color='#B71C1C',alpha=0.85,edgecolor='black',lw=0.5)
    for b,v in list(zip(b1,maps))+list(zip(b2,asrs)):
        ax2.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,f'{v:.2f}',ha='center',va='bottom',fontsize=8.5)
    ax2.set_xticks(x_); ax2.set_xticklabels(labels,rotation=20,ha='right',fontsize=9)
    ax2.set_ylabel('Score',fontsize=11); ax2.legend(fontsize=10)
    ax2.set_title('Effect of \u03bb_e / \u03bb_c Weighting on HashNet',fontsize=12,fontweight='bold')
    ax2.yaxis.grid(True,alpha=0.3); ax2.set_axisbelow(True)

    plt.suptitle('Dual-Threat AT Ablation: Evasion vs Collision Loss Weight',fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig6_dtat_ablation.png',bbox_inches='tight',dpi=300)
    plt.close()

def plot_fig7_cert_acr(cert_results, sigma_list, fig_dir):
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for method,sigma_res in cert_results.items():
        acr_v=[sigma_res[s]['acr_union'] for s in sigma_list if s in sigma_res]
        cf_v =[sigma_res[s]['cert_frac'] for s in sigma_list if s in sigma_res]
        c=METHOD_COLORS.get(method,'gray')
        axes[0].plot(sigma_list,acr_v,'o-',color=c,label=method,lw=2,ms=7)
        axes[1].plot(sigma_list,cf_v, 's-',color=c,label=method,lw=2,ms=7)

    axes[0].set_xlabel('Noise level sigma',fontsize=11); axes[0].set_ylabel('ACR — Avg Certified Radius (L2)',fontsize=11)
    axes[0].set_title('Union-Bound ACR vs Noise Level sigma',fontsize=12,fontweight='bold'); axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)
    
    axes[1].set_xlabel('Noise level sigma',fontsize=11); axes[1].set_ylabel('Certified Fraction',fontsize=11)
    axes[1].set_title('Certified Fraction vs Noise Level sigma',fontsize=12,fontweight='bold'); axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0,1.05)

    plt.suptitle('Certified Robustness via Randomized Smoothing (Union Bound)', fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig7_cert_acr_vs_sigma.png', bbox_inches='tight', dpi=300)
    plt.close()

def plot_fig8_hamming_ball_cert(cert_results, hamming_ts, sigma_plot, fig_dir):
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for method,sigma_res in cert_results.items():
        if sigma_plot not in sigma_res: continue
        r=sigma_res[sigma_plot]; c=METHOD_COLORS.get(method,'gray')
        acr_t=[r['acr_hamming'].get(t,0) for t in hamming_ts]
        cf_t =[r['cert_frac_hamming'].get(t,0) for t in hamming_ts]
        axes[0].plot(hamming_ts,acr_t,'o-',color=c,label=method,lw=2,ms=6)
        axes[1].plot(hamming_ts,cf_t, 's-',color=c,label=method,lw=2,ms=6)

    for ax in axes:
        ax.axvline(0,color='black',ls=':',alpha=0.5,lw=1)
        ax.grid(alpha=0.3)

    axes[0].set_xlabel('Hamming tolerance t (bits)',fontsize=11)
    axes[0].set_ylabel('ACR_t — Avg Certified Radius',fontsize=11)
    axes[0].set_title(f'Hamming-Ball ACR vs Tolerance  (sigma={sigma_plot})',fontsize=12,fontweight='bold')
    axes[0].legend(fontsize=9)

    axes[1].set_xlabel('Hamming tolerance t (bits)',fontsize=11)
    axes[1].set_ylabel('Certified Fraction',fontsize=11)
    axes[1].set_title(f'Certified Fraction vs Tolerance  (sigma={sigma_plot})',fontsize=12,fontweight='bold')
    axes[1].set_ylim(0,1.05); axes[1].legend(fontsize=9)

    plt.suptitle('Hamming-Ball Certification: Radius Grows with Retrieval Tolerance', fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig8_hamming_ball_cert.png',bbox_inches='tight',dpi=300)
    plt.close()

def plot_fig9_cert_histograms(cert_results, sigma_plot, fig_dir):
    n_m=len(cert_results)
    ncols=3; nrows=(n_m+ncols-1)//ncols
    fig,axes=plt.subplots(nrows,ncols,figsize=(15,4.5*nrows))
    axes=axes.flatten()
    for idx,(method,sigma_res) in enumerate(cert_results.items()):
        ax=axes[idx]
        if sigma_plot not in sigma_res: ax.set_visible(False); continue
        r=sigma_res[sigma_plot]; ra=r['r_union_arr']
        cert_r=ra[ra>0]
        ax.hist(cert_r,bins=40,color=METHOD_COLORS.get(method,'steelblue'), edgecolor='white',alpha=0.85,linewidth=0.4)
        if len(cert_r)>0: ax.axvline(cert_r.mean(),color='crimson',ls='--',lw=2,label=f'ACR={cert_r.mean():.4f}')
        ax.set_title(f'{method}  |  Certified: {len(cert_r)}/{len(ra)} ({len(cert_r)/len(ra)*100:.0f}%)', fontsize=10,fontweight='bold')
        ax.set_xlabel('Certified radius r (\u2113\u2082)',fontsize=9); ax.set_ylabel('Count',fontsize=9); ax.legend(fontsize=9); ax.grid(alpha=0.3)
    for i in range(n_m,len(axes)): axes[i].set_visible(False)
    plt.suptitle(f'Per-Image Certified Radius Distribution  (sigma={sigma_plot})', fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig9_cert_histograms.png',bbox_inches='tight',dpi=300)
    plt.close()

def plot_fig10_per_bit_analysis(cert_results, method_plot, sigma_plot, hash_bits, fig_dir):
    if method_plot in cert_results and sigma_plot in cert_results[method_plot]:
        r=cert_results[method_plot][sigma_plot]
        all_pl=np.stack([x['p_lower'] for x in r['per_image']])
        all_rd=np.stack([x['radii']   for x in r['per_image']])
        mean_pl=all_pl.mean(0)
        mean_rd_ma=np.where(all_rd>0,all_rd,np.nan)
        mean_bit_acr=np.nanmean(mean_rd_ma,axis=0)
        sort_idx=np.argsort(mean_bit_acr)[::-1]
        bit_idx=np.arange(hash_bits)

        fig,(ax1,ax2)=plt.subplots(2,1,figsize=(14,7))
        ax1.bar(bit_idx,mean_pl[sort_idx],color='#1565C0',edgecolor='white',alpha=0.8)
        ax1.axhline(0.5,color='crimson',ls='--',lw=2,label='p=0.5 (boundary)')
        ax1.fill_between([-0.5,hash_bits-0.5],[0.5,0.5],[1,1],alpha=0.07,color='green',label='Certified region')
        ax1.set_xlabel('Bit index (sorted by certifiability)',fontsize=11); ax1.set_ylabel('Mean p lower bound',fontsize=11)
        ax1.set_title(f'{method_plot} — Per-Bit Confidence Under Smoothing  (sigma={sigma_plot})', fontsize=12,fontweight='bold')
        ax1.set_ylim(0,1.05); ax1.legend(fontsize=10); ax1.grid(alpha=0.3)

        ax2.bar(bit_idx,mean_bit_acr[sort_idx],color='#2E7D32',edgecolor='white',alpha=0.8)
        ax2.set_xlabel('Bit index (sorted by certifiability)',fontsize=11); ax2.set_ylabel('Mean per-bit certified radius',fontsize=11)
        ax2.set_title(f'{method_plot} — Per-Bit ACR  (sigma={sigma_plot})',fontsize=12,fontweight='bold')
        ax2.grid(alpha=0.3)

        plt.suptitle('Per-Bit Certifiability — Identifies Boundary-Proximity Pattern', fontsize=13,fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{fig_dir}/fig10_per_bit_analysis.png',bbox_inches='tight',dpi=300)
        plt.close()

def plot_fig11_cert_at_comparison(cert_results, at_cert, at_methods, variants_cert, sigma_cmp, fig_dir):
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    bar_c=[VARIANT_COLORS[v] for v in variants_cert]

    for ax_i,method in enumerate(at_methods):
        ax=axes[ax_i]
        acr_vals=[]; cf_vals=[]
        for v in variants_cert:
            if v=='No defense':
                r=cert_results[method][sigma_cmp]
            else:
                r=at_cert[method].get(v,{'acr_union':0,'cert_frac':0})
            acr_vals.append(r['acr_union']); cf_vals.append(r['cert_frac'])
        x_=np.arange(len(variants_cert)); w_=0.35
        b1=ax.bar(x_-w_/2,acr_vals,w_,label='ACR',  color='#1565C0',alpha=0.85,edgecolor='black',lw=0.5)
        b2=ax.bar(x_+w_/2,cf_vals, w_,label='Cert%', color='#2E7D32',alpha=0.85,edgecolor='black',lw=0.5)
        for b,v in list(zip(b1,acr_vals))+list(zip(b2,cf_vals)):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.003,f'{v:.3f}', ha='center',va='bottom',fontsize=8)
        ax.set_xticks(x_); ax.set_xticklabels(variants_cert,rotation=15,ha='right')
        ax.set_ylabel(f'Value  (sigma={sigma_cmp})',fontsize=11)
        ax.set_title(f'{method}: Clean vs AT — Certified Radius',fontsize=12,fontweight='bold')
        ax.legend(fontsize=10); ax.yaxis.grid(True,alpha=0.3); ax.set_axisbelow(True)

    plt.suptitle('Does Adversarial Training Improve Certified Robustness? (Union Bound)', fontsize=13,fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig11_cert_at_comparison.png',bbox_inches='tight',dpi=300)
    plt.close()
