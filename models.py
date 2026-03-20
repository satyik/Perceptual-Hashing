import torch
import torch.nn as nn
from torchvision.models import resnet18

def _make_backbone(hash_bits):
    net = resnet18(weights=None)
    net.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc      = nn.Linear(512, hash_bits)
    return net

class STESign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):   return x.sign()
    @staticmethod
    def backward(ctx, g):  return g.clamp(-1, 1)

ste_sign = STESign.apply

class DSHNet(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
    def forward(self, x):  return self.backbone(x)
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()

class DPSHNet(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
    def forward(self, x):  return self.backbone(x)
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()

class HashNetModel(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits); self.alpha = 1.0
    def forward(self, x):  return torch.tanh(self.alpha * self.backbone(x))
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()
    def step_alpha(self, delta=0.1, max_alpha=10.0):
        self.alpha = min(self.alpha + delta, max_alpha)

class DHNNet(nn.Module):
    def __init__(self, hash_bits=32, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
    def forward(self, x):  return torch.tanh(self.backbone(x))
    @torch.no_grad()
    def get_hash(self, x): return torch.tanh(self.backbone(x)).sign()

class GreedyHashNet(nn.Module):
    def __init__(self, hash_bits=32, num_classes=10, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone   = _make_backbone(hash_bits)
        self.classifier = nn.Linear(hash_bits, num_classes)
    def forward(self, x):
        u = self.backbone(x); return u, ste_sign(u)
    @torch.no_grad()
    def get_hash(self, x): return self.backbone(x).sign()

class CSQNet(nn.Module):
    def __init__(self, hash_bits=32, num_classes=10, **kw):
        super().__init__(); self.hash_bits = hash_bits
        self.backbone = _make_backbone(hash_bits)
        self.register_buffer('centers', torch.sign(torch.randn(num_classes, hash_bits)))
    def forward(self, x):  return torch.tanh(self.backbone(x))
    @torch.no_grad()
    def get_hash(self, x): return torch.tanh(self.backbone(x)).sign()
    def get_center(self, labels): return self.centers[labels]

MODEL_REGISTRY = {
    'DSH': DSHNet, 'DPSH': DPSHNet, 'HashNet': HashNetModel,
    'DHN': DHNNet, 'GreedyHash': GreedyHashNet, 'CSQ': CSQNet
}

def build_model(name, hash_bits=32, **kw):
    return MODEL_REGISTRY[name](hash_bits=hash_bits, **kw)
