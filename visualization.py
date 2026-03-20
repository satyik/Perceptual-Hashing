import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torchvision.utils as vutils
import torch
import numpy as np

plt.rcParams.update({'font.size':11,'figure.dpi':150,'axes.spines.top':False, 'axes.spines.right':False})

METHOD_ORDER   = ['pHash','dHash','DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']
METHOD_COLORS  = {'pHash':'#90A4AE','dHash':'#78909C', 'DSH':'#42A5F5','DPSH':'#1E88E5','HashNet':'#D32F2F', 'DHN':'#7B1FA2','GreedyHash':'#388E3C','CSQ':'#F57C00'}
VARIANT_COLORS = {'No defense':'#546E7A','Standard':'#1565C0', 'TRADES':'#E65100','DualThreat':'#B71C1C'}
VARIANT_MARKERS = {'No defense':'X','Standard':'o','TRADES':'s','DualThreat':'^'}
VARIANT_SIZES   = {'No defense':200,'Standard':150,'TRADES':150,'DualThreat':150}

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
        ax.set_xticklabels(methods, rotation=30, ha='right', fontsize=10)
        ax.yaxis.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

    legend_patches = [mpatches.Patch(color='gray',alpha=0.4,label='Classical'), mpatches.Patch(color='blue',alpha=0.3,label='Deep CNN')]
    axes[0].legend(handles=legend_patches,fontsize=9,loc='upper left')
    plt.suptitle('Vulnerability Benchmark — CIFAR-10, k=32',fontsize=14,fontweight='bold',y=1.02)
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig1_benchmark_overview.png', bbox_inches='tight', dpi=300)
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
