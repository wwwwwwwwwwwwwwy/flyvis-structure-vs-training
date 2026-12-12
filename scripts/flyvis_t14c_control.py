"""t14c：判定 t14 的 0.917/0.967/1.000 是"运动时序"还是"静态位置"。

三种刺激条件，同一批 60 部片子、同一特征（T4a-d 每帧空间平均，4x20）、5 折 CV：

  A  original   与 t14 完全相同的片子（复现 0.917 / 0.967 / 1.000）
  B  shuffled   同一批片子，但每部把 20 帧随机打乱
                -> 位置集合不变、时序破坏。若 CV 仍高，说明用的是"去过的位置集合"，不是运动
  C  mirrored   两种方向**覆盖同一段位置**，只是顺序相反：
                  右: s0 -> s0+D
                  左: s0+D -> s0
                -> 位置集合完全相同、只有时序不同。这是唯一能单独证明"时序/方向"的对照
                -> 随机网络若无时序不对称，应回到 0.5；训练好的网络应 > 0.5

另加标签置换基线（打乱 y 后应 ~0.5），四舍五入级别的伪高分会被这一条挡住。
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
OUT = 'results/flyvis_t14c_control.json'
T4 = ['T4a', 'T4b', 'T4c', 'T4d']
F, N = 20, 721


def build(spec):
    cfg = flyvis.NetworkDir(ENS + '/000').config.network.to_dict()
    cfg['connectome']['file'] = spec
    return Network(**cfg)


def bar(s0, w, s1):
    """从 s0 线性走到 s1，共 F 帧。"""
    m = torch.full((1, F, 1, N), 0.5)
    for t in range(F):
        s = s0 + (s1 - s0) * t / max(F - 1, 1)
        s = max(0, min(int(s), N - w))
        m[0, t, 0, s:s + w] = 1.0
    return m


def make_set(kind, n, seed=SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in range(n):
        w = int(rng.integers(40, 121))
        if kind == 'mirrored':
            # 两种方向覆盖同一段 [s0, s0+D]
            D = int(rng.integers(120, 281))
            s0 = int(rng.integers(0, N - w - D))
            pos = bool(k % 2)
            m = bar(s0, w, s0 + D) if pos else bar(s0 + D, w, s0)
        else:
            s0 = int(rng.integers(0, N - w))
            pos = bool(k % 2)
            m = bar(s0, w, N - w) if pos else bar(s0, w, 0)
        xs.append(m)
        ys.append(1 if pos else 0)
    return torch.cat(xs, 0), np.array(ys)


def shuffle_frames(x, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    out = x.clone()
    for i in range(x.shape[0]):
        perm = torch.randperm(F, generator=g)
        out[i] = x[i][perm]
    return out


def features(net, x):
    types = net.connectome.nodes.to_df()['type'].values
    masks = {t: np.flatnonzero(types == t) for t in T4}
    st = net.fade_in_state(1.0, 1 / 50, x[:, 0])
    with torch.no_grad():
        r = net.simulate(x, 1 / 50, initial_state=st)
    return torch.cat([r[:, :, masks[t]].mean(2) for t in T4], dim=1).numpy()


def probe(X, y, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    s = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')
    return round(float(s.mean()), 4), round(float(s.std()), 4)


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()

    x_orig, y = make_set('original', N_MOVIES)
    x_mirr, y_mirr = make_set('mirrored', N_MOVIES)
    x_shuf = shuffle_frames(x_orig)
    print('[data] n=%d  original/mirrored/shuffled built (%.0f s)'
          % (N_MOVIES, time.time() - t0), flush=True)

    rows = []
    for tag, spec, ck in [('random_real', BASE, None),
                          ('random_s0', S0, None),
                          ('trained', BASE, 0)]:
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

        row = {'arm': tag}
        for cond, xx, yy in [('A_original', x_orig, y),
                             ('B_shuffled', x_shuf, y),
                             ('C_mirrored', x_mirr, y_mirr)]:
            acc, sd = probe(features(net, xx), yy)
            row[cond] = acc
            row[cond + '_sd'] = sd
            print('[%s] %-12s CV %.3f ± %.3f  (%.0f s)'
                  % (tag, cond, acc, sd, time.time() - t0), flush=True)

        # 标签置换基线（用 mirrored 特征 + 打乱的标签）
        rng = np.random.default_rng(12345)
        y_perm = rng.permutation(y_mirr)
        base, _ = probe(features(net, x_mirr), y_perm)
        row['D_label_permuted'] = base
        print('[%s] %-12s CV %.3f  (label permutation, should be ~0.5)'
              % (tag, 'D_permuted', base), flush=True)
        rows.append(row)

    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump({'n_movies': N_MOVIES,
                   'conditions': {
                       'A_original': 'bar sweeps to the far edge (as in t14)',
                       'B_shuffled': 'same movies, frames randomly permuted',
                       'C_mirrored': 'both directions cover the same [s0, s0+D], reversed order',
                       'D_label_permuted': 'mirrored features, labels permuted'},
                   'protocol': 'features = T4a-d per-frame spatial mean (4x20), 5-fold CV logistic regression',
                   'rows': rows, 'elapsed_s': round(time.time() - t0, 1)},
                  f, indent=1, ensure_ascii=False)
    print('\n=== 判定表 ===')
    for r in rows:
        print('  %-12s A %.3f  B %.3f  C %.3f  D %.3f'
              % (r['arm'], r['A_original'], r['B_shuffled'], r['C_mirrored'], r['D_label_permuted']))
    print('wrote', OUT)
    print('T14C_OK')


if __name__ == '__main__':
    main()
