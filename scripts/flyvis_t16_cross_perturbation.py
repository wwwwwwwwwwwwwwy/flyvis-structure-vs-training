"""t16：NS-probe 能不能跨"扰动类型"泛化？

到目前为止，算法只在 r2（边内重配 n_syn）这一类扰动上验证过。
若它只是"r2 专用探测器"，那价值有限；若它能同时看见另一类结构扰动，
说明它抓到的是"结构敏感性"这个更一般的方向。

两族扰动：
  P_r2   边内重配 n_syn（逐边和守恒）      —— 已验
  P_gp   全局置换（重排 key 顺序后按行灌 ckpt，逐边和被打散）—— 见 t6

四种组合：
  fit r2  -> test r2      （基线）
  fit r2  -> test gp      （跨族泛化 A）
  fit gp  -> test gp      （gp 自身基线）
  fit gp  -> test r2      （跨族泛化 B）
另加随机方向基线。

预注册判据（跑之前写死）：
  - 跨族 d_struct ≥ 0.5 且 ≥ 2× 随机方向  -> 判定为"跨扰动类型成立"
  - 0.2~0.5 -> 部分成立（同一族内成立，跨族减弱）
  - < 0.2 -> 不成立（算法是 r2 专用）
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
GP = 'fib25-fib19_v2.2_retino.json'      # t6 的全局置换臂
ENS = 'flow/0000'
MODELS = list(range(5))
N_MOVIES = 8
ALPHA = 0.994337
SHIFTS = [25, 50, 100]
K = 16
LAM = 1e-2
OUT = 'results/flyvis_t16_cross_perturbation.json'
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
        s0 = int(np.clip(int(rng.integers(0, N - w)) + shift, 0, N - w))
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


def load_overwrite(net, ck):
    """全局置换臂：按行灌 ckpt，不恢复结构（结构被 key 顺序打散）。"""
    net.load_state_dict(ck, strict=True)


def cohen_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((b.mean() - a.mean()) / (np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-12))


def fit_w(R_real, R_target, nuis):
    d = (R_target - R_real).mean(0).mean(0)
    A = np.zeros((d.size, d.size))
    for Rn in nuis:
        a = (Rn - R_real).mean(0).mean(0)
        A += np.outer(a, a)
    w = np.linalg.solve(A + LAM * np.eye(d.size), d)
    return w / (np.linalg.norm(w) + 1e-12)


def evaluate(R_real, R_target, w):
    return float(np.mean([cohen_d(R_real[m] @ w, R_target[m] @ w)
                          for m in range(R_real.shape[0])]))


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()
    xA = make_movies(N_MOVIES, 0, seed=11)
    xB = make_movies(N_MOVIES, 0, seed=999)
    shifts = {'A': {s: make_movies(N_MOVIES, s, 11) for s in SHIFTS},
              'B': {s: make_movies(N_MOVIES, s, 999) for s in SHIFTS}}
    print('[data] movies=%d/half  spec_gp=%s' % (N_MOVIES, GP), flush=True)

    ens = EnsembleView(ENS)
    cks = [torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                      weights_only=False)['network'] for i in MODELS]

    D = {k: {h: [] for h in ('A', 'B')} for k in
         ('real', 'r2', 'gp', 'amp', 'sh25', 'sh50', 'sh100')}

    for m, ck in enumerate(cks):
        nets = {'real': build(BASE), 'r2': build(R2), 'gp': build(GP)}
        load_keep(nets['real'], ck)
        load_keep(nets['r2'], ck)
        load_overwrite(nets['gp'], ck)          # 不恢复结构 = 全局置换
        for h, x in (('A', xA), ('B', xB)):
            D['real'][h].append(responses(nets['real'], x))
            D['r2'][h].append(responses(nets['r2'], x))
            D['gp'][h].append(responses(nets['gp'], x))
            for s in SHIFTS:
                D['sh%d' % s][h].append(responses(nets['real'], shifts[h][s]))
            sc = nets['real'].state_dict()['edges_syn_count']; raw = sc.clone()
            with torch.no_grad():
                sc.copy_(torch.log(torch.exp(raw) * ALPHA))
            D['amp'][h].append(responses(nets['real'], x))
            with torch.no_grad():
                sc.copy_(raw)
        print('[collect] model %d (%.0f s)' % (m, time.time() - t0), flush=True)

    def arr(k, h):
        X = np.concatenate(D[k][h], 0)
        return X.reshape(len(MODELS), -1, X.shape[1])

    Z = {k: {h: arr(k, h) for h in ('A', 'B')} for k in D}
    flat = Z['real']['A'].reshape(-1, Z['real']['A'].shape[-1])
    mu = flat.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat - mu, full_matrices=False)
    V = Vt[:K].T
    for k in Z:
        for h in Z[k]:
            Z[k][h] = ((Z[k][h].reshape(-1, Z[k][h].shape[-1]) - mu) @ V
                       ).reshape(len(MODELS), -1, K)

    nuis_A = [Z['amp']['A']] + [Z['sh%d' % s]['A'] for s in SHIFTS]
    cases = {}

    def run(name, fit_arm, test_arm):
        w = fit_w(Z['real']['A'], Z[fit_arm]['A'], nuis_A)
        ds = evaluate(Z['real']['A'], Z[test_arm]['A'], w)
        da = evaluate(Z['real']['A'], Z['amp']['A'], w)
        dp = float(np.mean([evaluate(Z['real']['A'], Z['sh%d' % s]['A'], w) for s in SHIFTS]))
        cases[name] = {'d_struct': round(ds, 4), 'd_amp': round(da, 4), 'd_pos': round(dp, 4)}
        print('[%s] d_struct %+.3f  d_amp %+.3f  d_pos %+.3f' % (name, ds, da, dp), flush=True)

    run('fit_r2_test_r2', 'r2', 'r2')
    run('fit_r2_test_gp', 'r2', 'gp')
    run('fit_gp_test_gp', 'gp', 'gp')
    run('fit_gp_test_r2', 'gp', 'r2')

    rng = np.random.default_rng(0)
    rr = [evaluate(Z['real']['A'], Z['gp']['A'],
                   (lambda v: v / np.linalg.norm(v))(rng.normal(size=K))) for _ in range(20)]
    cases['random_direction'] = {'d_struct': round(float(np.mean(rr)), 4)}

    out = {'purpose': 'does NS-probe generalise across perturbation TYPES?',
           'perturbations': {'r2': 'within-edge n_syn redistribution (per-edge sums preserved)',
                             'gp': 'global key-order permutation, structural sums broken'},
           'pre_registered': {'min_d_struct': 0.5, 'vs_random_x': 2},
           'pca_dim': K, 'lambda': LAM, 'n_models': len(MODELS),
           'cases': cases, 'elapsed_s': round(time.time() - t0, 1)}
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print('\n=== 跨扰动类型 ===')
    for k, v in cases.items():
        print('  %-18s d_struct %+.3f' % (k, v['d_struct']))
    print('wrote', OUT)
    print('T16_OK')


if __name__ == '__main__':
    main()
