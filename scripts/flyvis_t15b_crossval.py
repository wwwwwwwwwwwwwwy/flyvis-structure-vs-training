"""t15b：NS-probe 的严格验证——跨打乱泛化 + 跨刺激泛化。

t15 只用"在 r2_s0 上拟合的 w"去测 r2_s0，存在两类过拟合风险：
  1) 过拟合到**某一次特定的打乱**（换个种子还灵不灵？）
  2) 过拟合到**这批特定刺激**（换一半片子还灵不灵？）

这里做两个交叉验证：
  A. 交叉打乱：w 在 s0 上拟合 -> 在 s1（另一套打乱）上评估
  B. 交叉刺激：w 在上半批片子上拟合 -> 在下半批上评估
  C. 双重留出：w 在上半批 + s0 上拟合 -> 在下半批 + s1 上评估（最严格）

同时报三个量（与 t15 相同的判定）：
  d_struct（要大）、d_amp（要小）、d_pos（要小）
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
S1 = 'fib25-fib19_v2.2_retino_s1.json'
ENS = 'flow/0000'
MODELS = list(range(5))
N_MOVIES = 8
ALPHA = 0.994337
SHIFT = 50
K = 16
LAM = 1e-2
OUT = 'results/flyvis_t15b_crossvalidate.json'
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


def cohen_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((b.mean() - a.mean()) / (np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-12))


def fit_w(R_real, R_arm, R_amp, R_pos):
    """R_*: (models, n_movies, k)。返回权重 w 与方向。"""
    d = (R_arm - R_real).mean(0).mean(0)          # 跨模型跨片子平均
    a1 = (R_amp - R_real).mean(0).mean(0)
    a2 = (R_pos - R_real).mean(0).mean(0)
    A = np.outer(a1, a1) + np.outer(a2, a2)
    w = np.linalg.solve(A + LAM * np.eye(A.shape[0]), d)
    return w / (np.linalg.norm(w) + 1e-12)


def evaluate(R_real, R_target, w):
    """逐模型算 Cohen's d。"""
    ds = []
    for m in range(R_real.shape[0]):
        ds.append(cohen_d(R_real[m] @ w, R_target[m] @ w))
    return ds


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()
    xA = make_movies(N_MOVIES, 0)
    xB = make_movies(N_MOVIES, 0, seed=999)       # 独立刺激集
    xS = make_movies(N_MOVIES, SHIFT)

    ens = EnsembleView(ENS)
    cks = [torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                      weights_only=False)['network'] for i in MODELS]

    D = {}
    for arm, spec in [('real', BASE), ('s0', S0), ('s1', S1)]:
        D[arm] = {k: [] for k in ('A', 'B')}
    D['amp'] = {k: [] for k in ('A', 'B')}
    D['pos'] = {k: [] for k in ('A', 'B')}

    for m, ck in enumerate(cks):
        net_r, net_0, net_1 = build(BASE), build(S0), build(S1)
        for n in (net_r, net_0, net_1):
            load_keep(n, ck)
        D['real']['A'].append(responses(net_r, xA)); D['real']['B'].append(responses(net_r, xB))
        D['s0']['A'].append(responses(net_0, xA)); D['s0']['B'].append(responses(net_0, xB))
        D['s1']['A'].append(responses(net_1, xA)); D['s1']['B'].append(responses(net_1, xB))
        D['pos']['A'].append(responses(net_r, xS)); D['pos']['B'].append(responses(net_r, make_movies(N_MOVIES, SHIFT, seed=999)))

        sc = net_r.state_dict()['edges_syn_count']
        raw = sc.clone()
        with torch.no_grad():
            sc.copy_(torch.log(torch.exp(raw) * ALPHA))
        D['amp']['A'].append(responses(net_r, xA)); D['amp']['B'].append(responses(net_r, xB))
        with torch.no_grad():
            sc.copy_(raw)
        print('[collect] model %d (%.0f s)' % (m, time.time() - t0), flush=True)

    def arr(arm, half):
        X = np.concatenate(D[arm][half], 0)
        return X.reshape(len(MODELS), -1, X.shape[1])

    Z = {arm: {h: arr(arm, h) for h in ('A', 'B')} for arm in D}

    # PCA（real A 上拟合，全部共用）
    flat = Z['real']['A'].reshape(-1, Z['real']['A'].shape[-1])
    mu = flat.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    V = Vt[:K].T
    for arm in Z:
        for h in ('A', 'B'):
            Z[arm][h] = (Z[arm][h].reshape(-1, Z[arm][h].shape[-1]) - mu) @ V
            Z[arm][h] = Z[arm][h].reshape(len(MODELS), -1, V.shape[1])

    results = {}

    def run_case(name, fit_half, test_half, fit_arm, test_arm):
        w = fit_w(Z['real'][fit_half], Z[fit_arm][fit_half],
                  Z['amp'][fit_half], Z['pos'][fit_half])
        d_s = evaluate(Z['real'][test_half], Z[test_arm][test_half], w)
        d_a = evaluate(Z['real'][test_half], Z['amp'][test_half], w)
        d_p = evaluate(Z['real'][test_half], Z['pos'][test_half], w)
        results[name] = {
            'd_struct': {'mean': round(float(np.mean(d_s)), 4), 'per_model': [round(x, 3) for x in d_s]},
            'd_amp': {'mean': round(float(np.mean(d_a)), 4)},
            'd_pos': {'mean': round(float(np.mean(d_p)), 4)},
        }
        print('[%s] d_struct %+.3f  d_amp %+.3f  d_pos %+.3f'
              % (name, results[name]['d_struct']['mean'],
                 results[name]['d_amp']['mean'], results[name]['d_pos']['mean']), flush=True)

    run_case('same_shuffle_same_stim', 'A', 'A', 's0', 's0')     # t15 的做法（乐观）
    run_case('cross_shuffle', 'A', 'A', 's0', 's1')              # 换一套打乱
    run_case('cross_stim', 'A', 'B', 's0', 's0')                 # 换一批刺激
    run_case('cross_both', 'A', 'B', 's0', 's1')                 # 双重留出

    # 随机方向基线（同样双重留出）
    rng = np.random.default_rng(0)
    rr = []
    for _ in range(20):
        w = rng.normal(size=V.shape[1]); w /= np.linalg.norm(w)
        rr.append(np.mean(evaluate(Z['real']['B'], Z['s1']['B'], w)))
    results['random_direction_cross_both'] = {'d_struct': {'mean': round(float(np.mean(rr)), 4)}}

    out = {'algorithm': 'NS-probe', 'pca_dim': K, 'lambda': LAM,
           'n_models': len(MODELS), 'movies_per_half': N_MOVIES,
           'nuisances': {'amplitude': ALPHA, 'position': SHIFT},
           'cases': results, 'elapsed_s': round(time.time() - t0, 1)}
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print('\n=== 交叉验证汇总 ===')
    for k, v in results.items():
        print('  %-24s d_struct %+.3f' % (k, v['d_struct']['mean']))
    print('wrote', OUT)
    print('T15B_OK')


if __name__ == '__main__':
    main()
