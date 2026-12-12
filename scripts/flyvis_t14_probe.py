"""t14：随机网络的特征里到底有没有方向信息？用交叉验证的线性探针直接测。

比 t12 headonly（SGD 训 2 类、32 个 eval）干净得多：
  - 一次性批量前向 60 部片子（30 左 / 30 右），不走训练循环
  - 特征固定（T4 各类型空间平均），5 折交叉验证的 logistic regression
  - CV 准确率就是"可线性解码性"的直接估计，没有 SGD 的抖动

三条臂：
  random_real   随机初始化 + 真实结构
  random_s0     随机初始化 + r2 打乱结构
  trained       官方预训练模型（正对照，应该很高；不成立说明探针本身有问题）
"""
import io
import json
import os
import time

import numpy as np
import torch

import flyvis
from flyvis import EnsembleView
from flyvis.network import Network

BASE = 'fib25-fib19_v2.2.json'
S0 = 'fib25-fib19_v2.2_retino_s0.json'
ENS = 'flow/0000'
N_MOVIES = int(os.environ.get('N_MOVIES', '60'))
SEED = 0
OUT = 'results/flyvis_t14_probe.json'
T4 = ['T4a', 'T4b', 'T4c', 'T4d']


def build(spec):
    cfg = flyvis.NetworkDir(ENS + '/000').config.network.to_dict()
    cfg['connectome']['file'] = spec
    return Network(**cfg)


def movies(n, seed=SEED):
    rng = np.random.default_rng(seed)
    F, N = 20, 721
    xs, ys = [], []
    for k in range(n):
        w = int(rng.integers(40, 121))
        s0 = int(rng.integers(0, N - w))
        m = torch.full((1, F, 1, N), 0.5)
        pos = bool(k % 2)
        for t in range(F):
            s = s0 + (N - w - s0) * t / max(F - 1, 1) if pos else s0 - s0 * t / max(F - 1, 1)
            s = max(0, min(int(s), N - w))
            m[0, t, 0, s:s + w] = 1.0
        xs.append(m)
        ys.append(1 if pos else 0)
    return torch.cat(xs, 0), np.array(ys)


def features(net, x):
    types = net.connectome.nodes.to_df()['type'].values
    masks = {t: np.flatnonzero(types == t) for t in T4}
    st = net.fade_in_state(1.0, 1 / 50, x[:, 0])
    with torch.no_grad():
        r = net.simulate(x, 1 / 50, initial_state=st)      # (B, F, cells)
    feats = torch.cat([r[:, :, masks[t]].mean(2) for t in T4], dim=1)
    return feats.numpy(), int(r.shape[2])


def probe(X, y, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    s = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')
    return {'cv_mean': round(float(s.mean()), 4), 'cv_sd': round(float(s.std()), 4),
            'cv_folds': [round(float(v), 4) for v in s]}


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()
    x, y = movies(N_MOVIES)
    print('[data] movies=%d  left=%d right=%d' % (len(y), int((y == 1).sum()), int((y == 0).sum())), flush=True)

    rows = []
    for tag, spec, ck in [
        ('random_real', BASE, None),
        ('random_s0', S0, None),
        ('trained', BASE, 0),
    ]:
        torch.manual_seed(SEED)
        net = build(spec)
        if ck is not None:
            ens = EnsembleView(ENS)
            state = torch.load(ens[ck].get_checkpoint('best'), map_location='cpu',
                               weights_only=False)['network']
            own = net.state_dict()['edges_syn_count'].clone()
            net.load_state_dict(state, strict=True)
            with torch.no_grad():
                net.state_dict()['edges_syn_count'].copy_(own)
        X, n_cells = features(net, x)
        r = probe(X, y)
        r.update({'arm': tag, 'spec': spec, 'n_cells': n_cells,
                  'feat_shape': list(X.shape),
                  'feat_std_mean': round(float(X.std(0).mean()), 5)})
        rows.append(r)
        print('[arm] %-12s CV %.3f ± %.3f  (feat %s, %.0f s)'
              % (tag, r['cv_mean'], r['cv_sd'], X.shape, time.time() - t0), flush=True)

    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump({'n_movies': N_MOVIES, 'note': 'features = T4a-d spatial mean per frame, 5-fold CV logistic regression',
                   'rows': rows, 'elapsed_s': round(time.time() - t0, 1)}, f, indent=1, ensure_ascii=False)
    print('\n=== 可线性解码性（5 折 CV）===')
    for r in rows:
        print('  %-12s %.4f ± %.4f' % (r['arm'], r['cv_mean'], r['cv_sd']))
    print('wrote', OUT)
    print('T14_OK')


if __name__ == '__main__':
    main()
