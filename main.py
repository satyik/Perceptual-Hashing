import os
import torch
import numpy as np
import pandas as pd

import config
from dataset import get_loaders
from models import build_model
from train import train_model, at_standard_epoch, at_trades_epoch, at_dual_epoch
from evaluation import eval_deep, eval_collision
from classic_hashes import build_surrogate, eval_classic, phash_batch, dhash_batch
from certification import certify_dataset
from torch.optim.lr_scheduler import CosineAnnealingLR
import visualization

def main():
    print(f"Device : {config.device}")
    if config.device == 'cuda':
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    else:
        print("⚠️ No GPU detected — runtime will be ~10x slower")
    loaders, splits = get_loaders(config.DATA_ROOT, config.BATCH_SIZE)
    print(f"✓ Query: {len(splits['query'])}  Train: {len(splits['train'])}  DB: {len(splits['database'])}")

    DEEP_METHODS = ['DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']
    trained_models = {}

    print("\n--- 1. Training / Loading Deep Models ---")
    for method in DEEP_METHODS:
        ckpt = f"{config.CKPT_DIR}/{method}_best.pt"
        extra = dict(num_classes=10) if method in ('GreedyHash','CSQ') else {}
        model = build_model(method, hash_bits=config.HASH_BITS, **extra)
        
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=config.device).get('state_dict', model.state_dict()))
            print(f"  ✓ Loaded {method}")
        else:
            print(f"  Training {method} ({config.EPOCHS} epochs)")
            train_model(model, loaders['train'], method, config.EPOCHS, config.device, config.CKPT_DIR)
        
        trained_models[method] = model.to(config.device).eval()

    print("\n--- 2. Evaluating Standard Models ---")
    surrogate = build_surrogate(config.device)
    hash_size = max(4, min(8, int(config.HASH_BITS**0.5)))
    
    all_results = {}
    classic_results = {}
    for name, fn in [('pHash', phash_batch), ('dHash', dhash_batch)]:
        print(f"  Evaluating {name}...")
        res = eval_classic(fn, loaders['query'], surrogate, config.EPS_LIST, config.device, hash_size)
        classic_results[name] = res
        all_results[name] = res
        print(f"  {name} mAP={res['clean_mAP']:.4f}")

    for method, model in trained_models.items():
        print(f"  Evaluating {method}...")
        all_results[method] = eval_deep(model, method, loaders['query'], loaders['database'], config.device, config.EPS_LIST)
        r = all_results[method]
        print(f"    mAP={r['clean_mAP']:.4f}  FGSM_eps8 ASR={r.get('FGSM_eps8',{}).get('asr_evasion',0):.3f}")

    visualization.plot_fig1_benchmark(all_results, config.FIG_DIR)
    visualization.plot_fig2_vulnerability_curves(trained_models, loaders, config.device, config.FIG_DIR)
    if 'HashNet' in trained_models:
        visualization.plot_fig3_adversarial_examples(trained_models['HashNet'], loaders, config.device, config.FIG_DIR)

    print("\n--- 3. Collision Attack Evaluation ---")
    collision_results = {}
    for method, model in trained_models.items():
        collision_results[method] = eval_collision(model, method, loaders['query'], config.device, config.EPS_LIST)
        print(f"  {method} Collision ASR completed.")

    print("\n--- 4. Adversarial Training (HashNet & CSQ) ---")
    AT_METHODS  = ['HashNet','CSQ']
    AT_VARIANTS = [
        ('Standard',  dict(eps=8/255,alpha=2/255,steps=7,lam=1.0)),
        ('TRADES',    dict(eps=8/255,alpha=2/255,steps=7,beta=6.0)),
        ('DualThreat',dict(eps=8/255,alpha=2/255,steps=7,le=0.5,lc_w=0.5)),
    ]
    at_models = {}
    at_results = {}

    for method in AT_METHODS:
        at_models[method] = {}
        at_results[method] = {}
        extra = dict(num_classes=10) if method in ('GreedyHash','CSQ') else {}
        for variant_name, hparams in AT_VARIANTS:
            ckpt = f'{config.AT_CKPT_DIR}/{method}_{variant_name}_best.pt'
            model = build_model(method, hash_bits=config.HASH_BITS, **extra)

            if os.path.exists(ckpt):
                model.load_state_dict(torch.load(ckpt,map_location=config.device).get('state_dict', model.state_dict()))
                print(f"  ✓ Loaded AT {method}+{variant_name}")
            else:
                print(f"  Training AT {method} + {variant_name}")
                model = model.to(config.device)
                opt = torch.optim.Adam(model.parameters(), lr=config.LR_MAP[method], weight_decay=1e-4)
                sch = CosineAnnealingLR(opt, config.AT_EPOCHS, eta_min=config.LR_MAP[method]*0.01)
                best = float('inf')
                for ep in range(1, config.AT_EPOCHS+1):
                    if variant_name == 'Standard': stats = at_standard_epoch(model, loaders['train'], opt, method, config.device, **hparams)
                    elif variant_name == 'TRADES': stats = at_trades_epoch(model, loaders['train'], opt, method, config.device, **hparams)
                    else: stats = at_dual_epoch(model, loaders['train'], opt, method, config.device, **hparams)
                    sch.step()
                    if stats['total_loss'] < best:
                        best = stats['total_loss']
                        torch.save({'state_dict': model.state_dict()}, ckpt)
            
            at_models[method][variant_name] = model.to(config.device).eval()
            res = eval_deep(at_models[method][variant_name], method, loaders['query'], loaders['database'], config.device, [8/255])
            at_results[method][variant_name] = res

    visualization.plot_fig4_at_tradeoff(AT_METHODS, AT_VARIANTS, all_results, at_results, config.FIG_DIR)
    visualization.plot_fig5_at_comparison(AT_METHODS, ['No defense', 'Standard', 'TRADES', 'DualThreat'], all_results, at_results, config.FIG_DIR)

    print("\n--- 5. Dual-Threat AT Ablation ---")
    ablation_cfgs = [
        (1.0, 0.0, 'Evasion only'),
        (0.0, 1.0, 'Collision only'),
        (0.5, 0.5, 'Equal (default)'),
        (0.7, 0.3, 'Evasion-heavy'),
        (0.3, 0.7, 'Collision-heavy'),
    ]
    ablation_results = {}
    method_abl = 'HashNet'
    for le, lc_w, label in ablation_cfgs:
        ckpt = f'{config.AT_CKPT_DIR}/HashNet_ablation_{le}_{lc_w}.pt'
        model = build_model(method_abl, hash_bits=config.HASH_BITS)
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=config.device).get('state_dict', model.state_dict()))
        else:
            model = model.to(config.device)
            opt = torch.optim.Adam(model.parameters(), lr=config.LR_MAP[method_abl], weight_decay=1e-4)
            sch = CosineAnnealingLR(opt, max(config.AT_EPOCHS//2, 10), eta_min=1e-5)
            best = float('inf')
            for ep in range(1, max(config.AT_EPOCHS//2, 10)+1):
                s = at_dual_epoch(model, loaders['train'], opt, method_abl, config.device, 8/255, 2/255, 7, le, lc_w)
                sch.step()
                if s['total_loss'] < best:
                    best = s['total_loss']
                    torch.save({'state_dict': model.state_dict()}, ckpt)
        model = model.to(config.device).eval()
        r = eval_deep(model, method_abl, loaders['query'], loaders['database'], config.device, [8/255])
        ablation_results[label] = {
            'le': le, 'lc': lc_w, 'mAP': r['clean_mAP'],
            'pgd_asr': r.get('PGD_eps8', {}).get('asr_evasion', 0),
            'pgd_bfr': r.get('PGD_eps8', {}).get('bit_flip_rate', 0)
        }
    visualization.plot_fig6_dtat_ablation(ablation_results, config.FIG_DIR)

    print("\n--- 6. Certified Robustness ---")
    cert_results = {}
    for method, model in trained_models.items():
        print(f"  Certifying: {method}")
        cert_results[method] = {}
        for sigma in config.SIGMA_LIST:
            r = certify_dataset(model, loaders['query'], sigma, config.N_CERT, config.HAMMING_TS, config.device, max_images=None, verbose=False)
            cert_results[method][sigma] = r
    
    visualization.plot_fig7_cert_acr(cert_results, config.SIGMA_LIST, config.FIG_DIR)
    visualization.plot_fig8_hamming_ball_cert(cert_results, config.HAMMING_TS, 0.25, config.FIG_DIR)
    visualization.plot_fig9_cert_histograms(cert_results, 0.25, config.FIG_DIR)
    visualization.plot_fig10_per_bit_analysis(cert_results, 'HashNet', 0.25, config.HASH_BITS, config.FIG_DIR)

    print("\n--- 7. AT vs Clean Certified Radius ---")
    at_cert = {}
    SIGMA_CMP = 0.25
    for method in AT_METHODS:
        at_cert[method] = {}
        for vname, _ in AT_VARIANTS:
            model = at_models[method][vname]
            r = certify_dataset(model, loaders['query'], SIGMA_CMP, config.N_CERT, config.HAMMING_TS, config.device, max_images=None, verbose=False)
            at_cert[method][vname] = r
    visualization.plot_fig11_cert_at_comparison(cert_results, at_cert, AT_METHODS, ['No defense', 'Standard', 'TRADES', 'DualThreat'], SIGMA_CMP, config.FIG_DIR)

    print("\n--- 8. Saving CSV Tables ---")
    rows1, rows2, rows3 = [], [], []
    for method in ['pHash','dHash'] + DEEP_METHODS:
        r = all_results.get(method)
        if not r: continue
        rows1.append({
            'Method': method, 'mAP': r['clean_mAP'],
            'FGSM BFR': r.get('FGSM_eps8', {}).get('bit_flip_rate', float('nan')),
            'FGSM ASR': r.get('FGSM_eps8', {}).get('asr_evasion', float('nan')),
            'PGD BFR': r.get('PGD_eps8', {}).get('bit_flip_rate', float('nan')),
            'PGD ASR': r.get('PGD_eps8', {}).get('asr_evasion', float('nan')),
        })
    pd.DataFrame(rows1).set_index('Method').to_csv(f'{config.FIG_DIR}/table1_benchmark.csv')

    for method in AT_METHODS:
        r0 = all_results[method]
        rows2.append({'Method':method,'Defense':'No defense','mAP':r0['clean_mAP'],
            'FGSM ASR':r0.get('FGSM_eps8',{}).get('asr_evasion',float('nan')),
            'PGD ASR':r0.get('PGD_eps8',{}).get('asr_evasion',float('nan')),
            'PGD BFR':r0.get('PGD_eps8',{}).get('bit_flip_rate',float('nan'))})
        for vname, _ in AT_VARIANTS:
            r = at_results[method][vname]
            rows2.append({'Method':method,'Defense':vname,'mAP':r['clean_mAP'],
                'FGSM ASR':r.get('FGSM_eps8',{}).get('asr_evasion',float('nan')),
                'PGD ASR':r.get('PGD_eps8',{}).get('asr_evasion',float('nan')),
                'PGD BFR':r.get('PGD_eps8',{}).get('bit_flip_rate',float('nan'))})
    pd.DataFrame(rows2).set_index(['Method','Defense']).to_csv(f'{config.FIG_DIR}/table2_at_comparison.csv')

    for method, sres in cert_results.items():
        if 0.25 not in sres: continue
        r = sres[0.25]
        rows3.append({
            'Method': method, 'ACR (union)': r['acr_union'], 'Cert%': r['cert_frac']*100,
            'Consistent%': r['consist_frac']*100, 'Avg cert bits': r['avg_cert_bits'],
            'ACR (t=2)': r['acr_hamming'].get(2, 0), 'ACR (t=4)': r['acr_hamming'].get(4, 0)
        })
    pd.DataFrame(rows3).set_index('Method').to_csv(f'{config.FIG_DIR}/table3_certification.csv')

    coll_rows = []
    for method, r in collision_results.items():
        row = {'Method': method}; row.update(r); coll_rows.append(row)
    pd.DataFrame(coll_rows).set_index('Method').to_csv(f'{config.FIG_DIR}/table_collision.csv')

    print("\nFull Pipeline Complete! All models, CSVs, and PNG figures have been saved natively.")

    import glob
    figs = sorted(glob.glob(f'{config.FIG_DIR}/*.png'))
    csvs = sorted(glob.glob(f'{config.FIG_DIR}/*.csv'))

    print(f"\n{'='*60}")
    print(f"  All outputs saved to: {config.FIG_DIR}/")
    print(f"{'='*60}")
    print(f"\n  FIGURES ({len(figs)} PNG pairs):")
    for f in figs: print(f"    {os.path.basename(f)}")
    print(f"\n  TABLES ({len(csvs)} CSV files):")
    for f in csvs: print(f"    {os.path.basename(f)}")

    print(f"\n  CHECKPOINTS:")
    for f in sorted(glob.glob(f'{config.CKPT_DIR}/*.pt')+glob.glob(f'{config.AT_CKPT_DIR}/*.pt')):
        print(f"    {f}")

    print(f"\n{'='*60}")
    print("  FIGURE -> PAPER SECTION MAPPING")
    print("=" * 60)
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
        print(f"  {fig_name:<35} -> {desc}")

    print("\n✓ Project complete. All figures and tables ready for paper.")

if __name__ == '__main__':
    main()
