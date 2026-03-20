import torch
import torchvision
import torchvision.transforms as T
import numpy as np
from torch.utils.data import DataLoader, Dataset

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2023, 0.1994, 0.2010)

train_tfm = T.Compose([T.RandomCrop(32,padding=4), T.RandomHorizontalFlip(),
                        T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
test_tfm  = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])

class HashDS(Dataset):
    def __init__(self, base, indices, tfm=None):
        self.base = base; self.idx = indices; self.tfm = tfm
        self.targets = torch.tensor([base.targets[i] for i in indices], dtype=torch.long)
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        img, lbl = self.base[self.idx[i]]
        return self.tfm(img) if self.tfm else img, lbl

def get_splits(data_root='./data', seed=42):
    rng = np.random.default_rng(seed)
    raw_tr = torchvision.datasets.CIFAR10(data_root, train=True,  download=True, transform=None)
    raw_te = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=None)
    tl, el = np.array(raw_tr.targets), np.array(raw_te.targets)
    q_idx = np.concatenate([rng.choice(np.where(el==c)[0], 100, replace=False) for c in range(10)])
    tr_idx = np.concatenate([rng.choice(np.where(tl==c)[0], 500, replace=False) for c in range(10)])
    db_idx = np.arange(len(raw_tr))
    return {
        'query':    HashDS(raw_te, q_idx,  test_tfm),
        'train':    HashDS(raw_tr, tr_idx, train_tfm),
        'database': HashDS(raw_tr, db_idx, test_tfm),
    }

def get_loaders(data_root='./data', batch_size=128):
    splits = get_splits(data_root)
    loaders = {k: DataLoader(v, batch_size=batch_size, shuffle=(k=='train'),
                             num_workers=2, pin_memory=True)
               for k, v in splits.items()}
    return loaders, splits
