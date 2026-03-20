import os
import torch

QUICK_MODE   = False
HASH_BITS    = 32
EPOCHS       = 10  if QUICK_MODE else 50
AT_EPOCHS    = 10  if QUICK_MODE else 50
N_CERT       = 500 if QUICK_MODE else 10000
BATCH_SIZE   = 128
DATA_ROOT    = './data'
CKPT_DIR     = './checkpoints'
AT_CKPT_DIR  = './checkpoints_AT'
CERT_DIR     = './cert_results'
FIG_DIR      = './paper_figures'
EPS_LIST     = [4/255, 8/255]
PGD_STEPS    = 20
SIGMA_LIST   = [0.12, 0.25, 0.50, 1.00]
HAMMING_TS   = list(range(0, HASH_BITS//4 + 1))  # t = 0..8

for d in [CKPT_DIR, AT_CKPT_DIR, CERT_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

LR_MAP = {
    'DSH': 1e-4, 'DPSH': 1e-4, 'HashNet': 1e-4, 
    'DHN': 1e-4, 'GreedyHash': 1e-3, 'CSQ': 1e-4
}
