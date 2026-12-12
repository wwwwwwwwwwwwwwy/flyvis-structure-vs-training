"""t15c：NS-probe v2 —— 用「多个位置位移」张成混淆子空间，修掉 v1 的弱点。

v1 的弱点（t15b 实测）：位置混淆在**同刺激**下压得很好（d_pos=-0.021），
但换一半刺激后泄漏到 +0.459。原因：只用一个位移方向（+50）去代表"位置混淆"，
它在 A 刺激上估的方向不能覆盖 B 刺激上的位置效应。

v2 的改法：把位置扰动扩成一个**子空间**——
  amp（幅度）、shift +25 / +50 / +100（三个不同位移），
  A = Σ a_k a_kᵀ，w ∝ (A + λI)^{-1} d_struct。
即：w 要同时对"整个位置位移子空间"正交，而不只是对一个方向。

预先写死的判定（跑之前定）：
  - d_struct(cross_both) ≥ 0.5 且 ≥ 2× 随机方向   -> 结构检测成立
  - |d_pos|(cross_both) 从 v1 的 0.459 降到 < 0.25 -> 位置抵消的泛化修好
  - |d_amp| 仍 < 0.2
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
SHIFTS = [25, 50, 100]
K = 16
LAM = 1e-2
OUT = 'results/flyvis_t15c_nsprobe_v2.json'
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


def fit_w(R_real, R_target, nuisances):
    """nuisances: list of arrays (models, movies, k)。"""
    d = (R_target - R_real).mean(0).mean(0)
    A = np.zeros((d.size, d.size))
    for Rn in nuisances:
        a = (Rn - R_real).mean(0).mean(0)
        A += np.outer(a, a)
    w = np.linalg.solve(A + LAM * np.eye(d.size), d)
    return w / (np.linalg.norm(w) + 1e-12)


def evaluate(R_real, R_target, w):
    return [cohen_d(R_real[m] @ w, R_target[m] @ w) for m in range(R_real.shape[0])]


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()
    sets = {'A': make_movies(N_MOVIES, 0, seed=11),
            'B': make_movies(N_MOVIES, 0, seed=999)}
    shifts = {h: {s: make_movies(N_MOVIES, s, seed=11 if h == 'A' else 999) for s in SHIFTS}
              for h in ('A', 'B')}
    print('[data] movies=%d/half  shifts=%s  alpha=%.6f' % (N_MOVIES, SHIFTS, ALPHA), flush=True)

    ens = EnsembleView(ENS)
    cks = [torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                      weights_only=False)['network'] for i in MODELS]

    D = {k: {h: [] for h in ('A', 'B')} for k in
         ('real', 's0', 's1', 'amp', *['shift%d' % s for s in SHIFTS])}

    for m, ck in enumerate(cks):
        nets = {'real': build(BASE), 's0': build(S0), 's1': build(S1)}
        for n in nets.values():
            load_keep(n, ck)
        for h in ('A', 'B'):
            x = sets[h]
            D['real'][h].append(responses(nets['real'], x))
            D['s0'][h].append(responses(nets['s0'], x))
            D['s1'][h].append(responses(nets['s1'], x))
            for s in SHIFTS:
                D['shift%d' % s][h].append(responses(nets['real'], shifts[h][s]))
            sc = nets['real'].state_dict()['edges_syn_count']
            raw = sc.clone()
            with torch.no_grad():
                sc.copy_(torch.log(torch.exp(raw) * ALPHA))
            D['amp'][h].append(responses(nets['real'], x))
            with torch.no_grad():
                sc.copy_(raw)
        print('[collect] model %d (%.0f s)' % (m, time.time() - t0), flush=True)

    def arr(arm, h):
        X = np.concatenate(D[arm][h], 0)
        return X.reshape(len(MODELS), -1, X.shape[1])

    Z = {arm: {h: arr(arm, h) for h in ('A', 'B')} for arm in D}

    flat = Z['real']['A'].reshape(-1, Z['real']['A'].shape[-1])
    mu = flat.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    V = Vt[:K].T
    for arm in Z:
        for h in ('A', 'B'):
            Z[arm][h] = ((Z[arm][h].reshape(-1, Z[arm][h].shape[-1]) - mu) @ V
                         ).reshape(len(MODELS), -1, V.shape[1])

    nuis_A = [Z['amp']['A']] + [Z['shift%d' % s]['A'] for s in SHIFTS]
    nuis_B = [Z['amp']['B']] + [Z['shift%d' % s]['B'] for s in SHIFTS]

    cases = {}

    def run(name, fit_h, test_h, fit_arm, test_arm):
        w = fit_w(Z['real'][fit_h], Z[fit_arm][fit_h], nuis_A if fit_h == 'A' else nuis_B)
        ds = evaluate(Z['real'][test_h], Z[test_arm][test_h], w)
        da = evaluate(Z['real'][test_h], Z['amp'][test_h], w)
        dp = {s: float(np.mean(evaluate(Z['real'][test_h], Z['shift%d' % s][test_h], w)))
              for s in SHIFTS}
        cases[name] = {'d_struct': round(float(np.mean(ds)), 4),
                       'd_struct_per_model': [round(x, 3) for x in ds],
                       'd_amp': round(float(np.mean(da)), 4),
                       'd_pos': {('shift%d' % s): round(v, 4) for s, v in dp.items()},
                       'd_pos_mean': round(float(np.mean(list(dp.values()))), 4)}
        print('[%s] d_struct %+.3f  d_amp %+.3f  d_pos %s (mean %+.3f)'
              % (name, cases[name]['d_struct'], cases[name]['d_amp'],
                 cases[name]['d_pos'], cases[name]['d_pos_mean']), flush=True)

    run('same', 'A', 'A', 's0', 's0')
    run('cross_shuffle', 'A', 'A', 's0', 's1')
    run('cross_stim', 'A', 'B', 's0', 's0')
    run('cross_both', 'A', 'B', 's0', 's1')

    rng = np.random.default_rng(0)
    rr = []
    for _ in range(20):
        w = rng.normal(size=K); w /= np.linalg.norm(w)
        rr.append(np.mean(evaluate(Z['real']['B'], Z['s1']['B'], w)))
    cases['random_direction'] = {'d_struct': round(float(np.mean(rr)), 4)}

    out = {'version': 'v2: nuisance subspace spanned by amp + shifts %s' % SHIFTS,
           'pre_registered': {'d_struct_min': 0.5, 'vs_random_x': 2,
                              'd_pos_target': '<0.25 (v1 was 0.459)', 'd_amp_max': 0.2},
           'pca_dim': K, 'lambda': LAM, 'n_models': len(MODELS),
           'movies_per_half': N_MOVIES, 'cases': cases,
           'elapsed_s': round(time.time() - t0, 1)}
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print('\n=== v2 汇总 ===')
    for k, v in cases.items():
        print('  %-16s d_struct %+.3f' % (k, v['d_struct']))
    print('wrote', OUT)
    print('T15C_OK')


if __name__ == '__main__':
    main()
