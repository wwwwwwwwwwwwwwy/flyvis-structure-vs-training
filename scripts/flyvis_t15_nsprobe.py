"""t15：NS-probe —— 对混杂方向正交的结构敏感性读出（新算法 + 验证）。

动机（来自本项目已有的两个事实）：
  1. 全屏闪光读出对 r2 结构打乱只变化 ~0.6%，因为均匀输入下响应只依赖每条边的突触总和，
     而 r2 恰好保持该总和 -> 这类读出对结构在数学上是"盲"的（null space）。
  2. 空间 DSI 能看见（~8%），但它是"人选的读出"，不是最优的，且会被幅度/位置等
     与结构无关的变化污染。

算法（三步，全部可计算、无训练、无梯度）：
  A. 采集同一批权重在三种"变化"下的响应：
       real      真实结构
       r2        结构打乱（我们要检测的信号）
       amp       全局突触幅度 ×0.9943（混杂 1：幅度）
       pos       刺激整体平移 +50 列（混杂 2：位置）
  B. 在 PCA 子空间里估计两个方向：
       d_struct = mean(R_r2) − mean(R_real)
       a_amp    = mean(R_amp) − mean(R_real)
       a_pos    = mean(R_pos) − mean(R_real)
  C. 解一个"正交化"问题，得到读出权重 w：
       maximize  (w·d_struct)^2 / (w·(a_amp a_amp^T + a_pos a_pos^T)w + λ|w|^2)
     => w ∝ (A + λI)^{-1} d_struct
     即：沿结构方向投影，同时把幅度/位置方向压掉。

验证（留一模型，n=5）：
  - 结构效应量：在留出的模型上，w 投影的 r2 vs real 的 Cohen's d
  - 混杂泄漏：同一 w 下 amp vs real、pos vs real 的效应量（应显著更小）
  - 三个基线对比：全特征均值（flash 式）、逐细胞 |DSI|、随机方向 w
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
R2 = 'fib25-fib19_v2.2_retino_s0.json'
ENS = 'flow/0000'
MODELS = list(range(5))
N_MOVIES = 6
ALPHA = 0.994337
SHIFT = 50
N_PCA = 32
LAM = 1e-2
OUT = 'results/flyvis_t15_nsprobe.json'
T4 = ['T4a', 'T4b', 'T4c', 'T4d']
F, N = 20, 721


def build(spec):
    cfg = flyvis.NetworkDir(ENS + '/000').config.network.to_dict()
    cfg['connectome']['file'] = spec
    return Network(**cfg)


def bar(s0, w, pos):
    m = torch.full((1, F, 1, N), 0.5)
    s1 = (N - w) if pos else 0
    for t in range(F):
        s = s0 + (s1 - s0) * t / max(F - 1, 1)
        s = max(0, min(int(s), N - w))
        m[0, t, 0, s:s + w] = 1.0
    return m


def make_movies(n, shift=0, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        w = int(rng.integers(40, 121))
        s0 = int(rng.integers(0, N - w))
        s0 = int(np.clip(s0 + shift, 0, N - w))
        out.append(bar(s0, w, bool(k % 2)))
    return torch.cat(out, 0)


def responses(net, x):
    types = net.connectome.nodes.to_df()['type'].values
    mask = np.isin(types, T4)
    st = net.fade_in_state(1.0, 1 / 50, x[:, 0])
    with torch.no_grad():
        r = net.simulate(x, 1 / 50, initial_state=st)
    return r[:, :, mask].reshape(x.shape[0], -1).numpy()


def load_keep(net, ck):
    own = net.state_dict()['edges_syn_count'].clone()
    net.load_state_dict(ck, strict=True)
    with torch.no_grad():
        net.state_dict()['edges_syn_count'].copy_(own)
    assert torch.equal(net.state_dict()['edges_syn_count'], own)


def cohen_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-12
    return float((b.mean() - a.mean()) / pooled)


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()
    x_base = make_movies(N_MOVIES, 0)
    x_shift = make_movies(N_MOVIES, SHIFT)
    print('[data] movies=%d  shift=%d  alpha=%.6f' % (N_MOVIES, SHIFT, ALPHA), flush=True)

    ens = EnsembleView(ENS)
    cks = [torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                      weights_only=False)['network'] for i in MODELS]

    # 采集：四臂
    data = {k: [] for k in ('real', 'r2', 'amp', 'pos')}
    for m, ck in enumerate(cks):
        net_r = build(BASE)
        net_s = build(R2)
        load_keep(net_r, ck)
        load_keep(net_s, ck)
        data['real'].append(responses(net_r, x_base))
        data['r2'].append(responses(net_s, x_base))
        data['pos'].append(responses(net_r, x_shift))
        # 幅度臂：只改 syn_count 的全局尺度
        sc = net_r.state_dict()['edges_syn_count']
        with torch.no_grad():
            sc.mul_(1.0)
            raw = sc.clone()
        # syn_count 是 log 值语义：乘 alpha 要作用在 exp 上
        with torch.no_grad():
            sc.copy_(torch.log(torch.exp(raw) * ALPHA))
            assert torch.allclose(torch.exp(sc), torch.exp(raw) * ALPHA, atol=1e-4)
        data['amp'].append(responses(net_r, x_base))
        with torch.no_grad():
            sc.copy_(raw)
        print('[collect] model %d done (%.0f s)' % (m, time.time() - t0), flush=True)

    def stack(arm):
        return np.concatenate(data[arm], 0)          # (models*movies, D)

    X = {k: stack(k) for k in data}

    # PCA（在 real 上拟合，全部臂共用）
    mu = X['real'].mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X['real'] - mu, full_matrices=False)
    k = min(N_PCA, Vt.shape[0])          # 样本数限制：5 模型 x 6 片 = 30
    V = Vt[:k].T
    Z = {k: (X[k] - mu) @ V for k in X}

    def mean_response(arm):
        return Z[arm].reshape(len(MODELS), N_MOVIES, -1).mean(1)   # (models, k)

    R_real, R_r2 = mean_response('real'), mean_response('r2')
    R_amp, R_pos = mean_response('amp'), mean_response('pos')

    d_struct = (R_r2 - R_real).mean(0)
    a_amp = (R_amp - R_real).mean(0)
    a_pos = (R_pos - R_real).mean(0)

    A = np.outer(a_amp, a_amp) + np.outer(a_pos, a_pos)
    w = np.linalg.solve(A + LAM * np.eye(k), d_struct)
    w /= np.linalg.norm(w) + 1e-12

    # 留一模型验证
    def proj(Zarm, model):
        # 该模型的逐片投影
        zs = Z[Zarm].reshape(len(MODELS), N_MOVIES, -1)[model]
        return zs @ w

    loo = []
    for m in range(len(MODELS)):
        idx = [i for i in range(len(MODELS)) if i != m]
        d_m = (R_r2[idx] - R_real[idx]).mean(0)
        a1 = (R_amp[idx] - R_real[idx]).mean(0)
        a2 = (R_pos[idx] - R_real[idx]).mean(0)
        Am = np.outer(a1, a1) + np.outer(a2, a2)
        wm = np.linalg.solve(Am + LAM * np.eye(k), d_m)
        wm /= np.linalg.norm(wm) + 1e-12

        def p(arm):
            return (Z[arm].reshape(len(MODELS), N_MOVIES, -1)[m]) @ wm

        loo.append({
            'model': m,
            'd_struct': cohen_d(p('real'), p('r2')),
            'd_amp': cohen_d(p('real'), p('amp')),
            'd_pos': cohen_d(p('real'), p('pos')),
        })
        print('[LOO %d] d_struct %+.3f  |d_amp| %.3f  |d_pos| %.3f'
              % (m, loo[-1]['d_struct'], abs(loo[-1]['d_amp']), abs(loo[-1]['d_pos'])),
              flush=True)

    # 基线 1：全特征均值（flash 式，标量）
    def naive(arm, m):
        return (Z[arm].reshape(len(MODELS), N_MOVIES, -1)[m]).mean(1)

    base = []
    for m in range(len(MODELS)):
        base.append({'model': m,
                     'd_struct': cohen_d(naive('real', m), naive('r2', m)),
                     'd_amp': cohen_d(naive('real', m), naive('amp', m)),
                     'd_pos': cohen_d(naive('real', m), naive('pos', m))})

    # 基线 2：随机方向（20 次取均值）
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(20):
        wr = rng.normal(size=k); wr /= np.linalg.norm(wr)
        ds = [cohen_d((Z['real'].reshape(5, N_MOVIES, -1)[m]) @ wr,
                      (Z['r2'].reshape(5, N_MOVIES, -1)[m]) @ wr) for m in range(5)]
        da = [cohen_d((Z['real'].reshape(5, N_MOVIES, -1)[m]) @ wr,
                      (Z['amp'].reshape(5, N_MOVIES, -1)[m]) @ wr) for m in range(5)]
        rand.append({'d_struct': float(np.mean(ds)), 'd_amp': float(np.mean(da))})

    def stat(rows, key):
        v = np.array([r[key] for r in rows], float)
        return {'mean': round(float(v.mean()), 4), 'sd': round(float(v.std(ddof=1)), 4),
                'n_pos': int((v > 0).sum()), 'n': int(len(v))}

    out = {
        'algorithm': 'NS-probe: w ∝ (A_nuisance + λI)^{-1} d_struct, evaluated on PCA-%d subspace' % N_PCA,
        'nuisances': {'amplitude': 'syn_count × %.6f' % ALPHA, 'position': 'stimulus shift +%d cols' % SHIFT},
        'n_models': len(MODELS), 'n_movies': N_MOVIES, 'lambda': LAM, 'pca_dim': int(k),
        'ns_probe': {k: stat(loo, k) for k in ('d_struct', 'd_amp', 'd_pos')},
        'baseline_mean_feature': {k: stat(base, k) for k in ('d_struct', 'd_amp', 'd_pos')},
        'baseline_random_direction': {k: stat(rand, k) for k in ('d_struct', 'd_amp')},
        'per_model_loo': loo, 'per_model_baseline': base,
        'elapsed_s': round(time.time() - t0, 1),
    }
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print('\n=== 结果（留一模型，n=%d）===' % len(MODELS))
    for name in ('ns_probe', 'baseline_mean_feature', 'baseline_random_direction'):
        s = out[name]
        print('  %-24s d_struct %+.3f ± %.3f   d_amp %+.3f   d_pos %s'
              % (name, s['d_struct']['mean'], s['d_struct']['sd'],
                 s['d_amp']['mean'],
                 ('%+.3f' % s['d_pos']['mean']) if 'd_pos' in s else 'n/a'))
    print('wrote', OUT)
    print('T15_OK')


if __name__ == '__main__':
    main()
