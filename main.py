import os
import torch
import numpy as np

import config
from dataset import get_loaders
from models import build_model
from train import train_model
from evaluation import eval_deep, eval_collision
from classic_hashes import build_surrogate, eval_classic, phash_batch, dhash_batch

def main():
    print(f"Device : {config.device}")
    loaders, splits = get_loaders(config.DATA_ROOT, config.BATCH_SIZE)
    print(f"✓ Query: {len(splits['query'])}  Train: {len(splits['train'])}  DB: {len(splits['database'])}")

    DEEP_METHODS = ['DSH','DPSH','HashNet','DHN','GreedyHash','CSQ']
    trained_models = {}

    print("\n--- Training / Loading Deep Models ---")
    for method in DEEP_METHODS:
        ckpt = f"{config.CKPT_DIR}/{method}_best.pt"
        extra = dict(num_classes=10) if method in ('GreedyHash','CSQ') else {}
        model = build_model(method, hash_bits=config.HASH_BITS, **extra)
        
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=config.device)['state_dict'])
            print(f"  ✓ Loaded {method}")
        else:
            print(f"  Training {method} ({config.EPOCHS} epochs)")
            train_model(model, loaders['train'], method, config.EPOCHS, config.device, config.CKPT_DIR)
        
        trained_models[method] = model.to(config.device).eval()

    print("\n--- Evaluating Models ---")
    surrogate = build_surrogate(config.device)
    hash_size = max(4, min(8, int(config.HASH_BITS**0.5)))
    
    all_results = {}
    for name, fn in [('pHash', phash_batch), ('dHash', dhash_batch)]:
        print(f"  Evaluating {name}...")
        all_results[name] = eval_classic(fn, loaders['query'], surrogate, config.EPS_LIST, config.device, hash_size)
        print(f"  {name} mAP={all_results[name]['clean_mAP']:.4f}")

    for method, model in trained_models.items():
        print(f"  Evaluating {method}...")
        all_results[method] = eval_deep(model, method, loaders['query'], loaders['database'], config.device, config.EPS_LIST)
        r = all_results[method]
        print(f"    mAP={r['clean_mAP']:.4f}  FGSM_eps8 ASR={r.get('FGSM_eps8',{}).get('asr_evasion',0):.3f}")

    print("\nSetup is successfully modularized into:")
    print(" - config.py: Global constants")
    print(" - models.py: Network definitions (DSH, HashNet, CSQ, etc)")
    print(" - dataset.py: CIFAR-10 data loaders")
    print(" - losses.py: Loss criteria")
    print(" - attacks.py: PGD, FGSM routines")
    print(" - evaluation.py: mAP, BFR, ASR computations")
    print(" - train.py: Training algorithms and Adv Training loops")
    print(" - classic_hashes.py: Baselines (pHash/dHash)")
    print(" - certification.py: Randomized smoothing guarantees")
    print("\nYou can extend this main.py to call Adv Training and plotting routines from the modules!")

if __name__ == '__main__':
    main()
