"""检查：换 torch.manual_seed 是否真的改变 RandomNetwork 的初始化？"""
import hashlib

import numpy as np
import torch

import flyvis
from flyvis.network import Network

BASE = 'fib25-fib19_v2.2.json'


def build(spec=BASE):
    cfg = flyvis.NetworkDir('flow/0000/000').config.network.to_dict()
    cfg['connectome']['file'] = spec
    return Network(**cfg)


def fp(net):
    sd = net.state_dict()
    parts = []
    for k in sorted(sd):
        v = sd[k].detach().cpu().numpy()
        parts.append(k + ':' + hashlib.sha256(np.ascontiguousarray(np.round(v, 6)).tobytes()).hexdigest()[:12])
    return parts


torch.manual_seed(0)
a = build()
torch.manual_seed(12345)
b = build()

fa, fb = fp(a), fp(b)
print("same tensors?", fa == fb)
for x, y in zip(fa, fb):
    flag = "  " if x == y else "**"
    print("%s %-22s %s | %s" % (flag, x.split(':')[0], x.split(':')[1], y.split(':')[1]))

# 再确认：同一 seed 重新 build 是否稳定
torch.manual_seed(0)
c = build()
print("\nsame seed reproducible?", fp(c) == fa)
