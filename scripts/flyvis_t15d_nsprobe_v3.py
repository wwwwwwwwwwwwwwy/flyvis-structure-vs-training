"""t15d：NS-probe v3 —— 用多个打乱估计"结构方向"，再在未参与拟合的打乱上测试。

v2 的矛盾：
  位置子空间压得越好，对"单次未见过的打乱"越不敏感（cross_shuffle 0.582 -> 0.271）。
  原因：单次打乱的 d 里含大量"这一次打乱特有"的成分。

v3 的改法：结构方向不再取单次打乱，而是取**多个打乱的平均**
  d_struct = mean_{s in {s0,s1}} (R_s - R_real)
  然后用它去测 **s2（完全没参与拟合）**。

预注册判据（跑之前定死）：
  - d_struct(s2, B 刺激) ≥ 0.5           -> 对未见打乱的结构检测成立
  - ≥ 2 × 随机方向
  - d_amp < 0.2，d_pos 均值 < 0.25       -> 混淆仍被压住
  - 且 d_struct(s2, B) > v2 的 cross_shuffle(0.271)  -> 多打乱平均确实有增益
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
SHUF = ['fib25-fib19_v2.2_retino_s0.json',
        'fib25-fib19_v2.2_retino_s1.json',
        'fib25-fib19_v2.2_retino_s2.json']
ENS = 'flow/0000'
MODELS = list(range(5))
N_MOVIES = 8
ALPHA = 0.994337
SHIFTS = [25, 50, 100]
K = 16
LAM = 1e-2
OUT = 'results/flyvis_t15d_nsprobe_v3.json'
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


def fit_w(R_real, R_targets, nuisances):
    """R_targets: list of arrays; 用它们的平均作为结构方向。"""
    d = np.mean([(Rt - R_real).mean(0).mean(0) for Rt in R_targets], axis=0)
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

    ens = EnsembleView(ENS)
    cks = [torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                      weights_only=False)['network'] for i in MODELS]

    D = {k: [] for k in ('real', 's0', 's1', 's2', 'amp', 'sh25', 'sh50', 'sh100')}
    for m, ck in enumerate(cks):
        spec_map = {'real': BASE, 's0': SHUF[0], 's1': SHUF[1], 's2': SHUF[2]}
        nets = {k: build(v) for k, v in spec_map.items()}
        for n in nets.values():
            load_keep(n, ck)
        # A 半：real + 三个打乱 + 混淆
        xA = sets['A']
        D['real'].append(responses(nets['real'], xA))
        for i in range(3):
            D['s%d' % i].append(responses(nets['s%d' % i], xA))
        for s in SHIFTS:
            D['sh%d' % s].append(responses(nets['real'], shifts['A'][s]))
        sc = nets['real'].state_dict()['edges_syn_count']
        raw = sc.clone()
        with torch.no_grad():
            sc.copy_(torch.log(torch.exp(raw) * ALPHA))
        D['amp'].append(responses(nets['real'], xA))
        with torch.no_grad():
            sc.copy_(raw)
        print('[collect] model %d (%.0f s)' % (m, time.time() - t0), flush=True)

    # B 半（只测）：real / s2 / 混淆
    DB = {k: [] for k in ('real', 's2', 'amp', 'sh25', 'sh50', 'sh100')}
    for m, ck in enumerate(cks):
        r = build(BASE); q = build(SHUF[2])
        load_keep(r, ck); load_keep(q, ck)
        xB = sets['B']
        DB['real'].append(responses(r, xB))
        DB['s2'].append(responses(q, xB))
        for s in SHIFTS:
            DB['sh%d' % s].append(responses(r, shifts['B'][s]))
        sc = r.state_dict()['edges_syn_count']; raw = sc.clone()
        with torch.no_grad():
            sc.copy_(torch.log(torch.exp(raw) * ALPHA))
        DB['amp'].append(responses(r, xB))
        with torch.no_grad():
            sc.copy_(raw)
        print('[collect-B] model %d (%.0f s)' % (m, time.time() - t0), flush=True)

    def arr(dct, k, n_models=len(MODELS)):
        X = np.concatenate(dct[k], 0)
        return X.reshape(n_models, -1, X.shape[1])

    ZA = {k: arr(D, k) for k in D}
    ZB = {k: arr(DB, k) for k in DB}

    flat = ZA['real'].reshape(-1, ZA['real'].shape[-1])
    mu = flat.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    V = Vt[:K].T
    for Z in (ZA, ZB):
        for k in Z:
            Z[k] = ((Z[k].reshape(-1, Z[k].shape[-1]) - mu) @ V).reshape(len(MODELS), -1, K)

    nuis_A = [ZA['amp']] + [ZA['sh%d' % s] for s in SHIFTS]
    cases = {}

    def run(name, targets, test_arm, nuis, Zt):
        w = fit_w(ZA['real'], [ZA[t] for t in targets], nuis_A)
        ds = evaluate(Zt['real'], Zt[test_arm], w)
        da = evaluate(Zt['real'], Zt['amp'], w)
        dp = {s: float(np.mean(evaluate(Zt['real'], Zt['sh%d' % s], w))) for s in SHIFTS}
        cases[name] = {'d_struct': round(float(np.mean(ds)), 4),
                       'per_model': [round(x, 3) for x in ds],
                       'd_amp': round(float(np.mean(da)), 4),
                       'd_pos_mean': round(float(np.mean(list(dp.values()))), 4)}
        print('[%s] d_struct %+.3f  d_amp %+.3f  d_pos %+.3f'
              % (name, cases[name]['d_struct'], cases[name]['d_amp'],
                 cases[name]['d_pos_mean']), flush=True)

    run('fit_s0_test_s0', ['s0'], 's0', nuis_A, ZA)
    run('fit_s0_test_s2', ['s0'], 's2', nuis_A, ZA)          # 单打乱 -> 未见打乱
    run('fit_s0s1_test_s2', ['s0', 's1'], 's2', nuis_A, ZA)   # 多打乱平均 -> 未见打乱
    run('fit_s0s1_test_s2_B', ['s0', 's1'], 's2', nuis_A, ZB) # 再换刺激（最严格）

    rng = np.random.default_rng(0)
    rr = [np.mean(evaluate(ZB['real'], ZB['s2'], (lambda v: v / np.linalg.norm(v))(rng.normal(size=K))))
          for _ in range(20)]
    cases['random_direction'] = {'d_struct': round(float(np.mean(rr)), 4)}

    out = {'version': 'v3: structure direction averaged over {s0,s1}, tested on unseen s2',
           'pre_registered': {'d_struct_min': 0.5, 'vs_random_x': 2,
                              'd_amp_max': 0.2, 'd_pos_mean_max': 0.25,
                              'beat_v2_cross_shuffle': 0.271},
           'pca_dim': K, 'lambda': LAM, 'n_models': len(MODELS),
           'cases': cases, 'elapsed_s': round(time.time() - t0, 1)}
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print('\n=== v3 汇总 ===')
    for k, v in cases.items():
        print('  %-22s d_struct %+.3f' % (k, v['d_struct']))
    print('wrote', OUT)
    print('T15D_OK')


if __name__ == '__main__':
    main()
