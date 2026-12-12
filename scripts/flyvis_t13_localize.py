"""t13：结构效应定位——只打乱某一层的接线，看 T4 方向选择性掉多少。

臂：
  real        不打乱（锚点）
  gain_R      只打乱 R* -> 层/髓质
  gain_L      只打乱 层/Am/C2/C3 -> 髓质
  gain_T4     只打乱 * -> T4a-d
  gain_T5     只打乱 * -> T5a-d
  gain_all    全部打乱（r2 锚点）

关键工程细节（踩过两次坑）：
  1. spec 文件名必须带 seed。datamate 按"同一文件路径"缓存连接组，换内容不换名字
     会静默拿回上一次的网络（实测：两个不同 seed 给出逐位相同的结果）。
  2. 每个臂都重新 build，再 load_keep 结构，断言结构未被 ckpt 覆盖。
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
SPEC_DIR = os.path.join(os.path.dirname(flyvis.__file__), 'connectome')
ENS = 'flow/0000'
MODELS = list(range(5))
N_HEX, F, DT = 721, 20, 1 / 50
SEEDS = [int(x) for x in os.environ.get('SHUFFLE_SEEDS', '0').split(',')]
OUT = os.environ.get('OUT', 'results/flyvis_t13_localize.json')

PHOTO = lambda t: t.startswith('R') and t[1:2].isdigit()
LAMINA = lambda t: t.startswith('L') or t in ('Am', 'C2', 'C3')
T4 = lambda t: t.startswith('T4')
T5 = lambda t: t.startswith('T5')


def load_spec(name):
    return json.load(io.open(os.path.join(SPEC_DIR, name), encoding='utf-8'))


def shuffle_edges(spec, pred, seed=0):
    """只对满足 pred(src, tar) 的边做边内 n_syn 重配（逐边和守恒）。"""
    rng = np.random.default_rng(seed)
    out = json.loads(json.dumps(spec))
    n_edges = n_moved = 0
    for e in out['edges']:
        if not pred(e['src'], e['tar']):
            continue
        offs = e.get('offsets', [])
        nz = [i for i, (_, v) in enumerate(offs) if v]
        if len(nz) < 2:
            continue
        vals = [offs[i][1] for i in nz]
        perm = rng.permutation(len(vals))
        for k, i in enumerate(nz):
            offs[i][1] = vals[perm[k]]
        n_edges += 1
        if any(perm[k] != k for k in range(len(perm))):
            n_moved += 1
    return out, n_edges, n_moved


def write_spec(spec, name):
    p = os.path.join(SPEC_DIR, name)
    with io.open(p, 'w', encoding='utf-8') as f:
        json.dump(spec, f)
    return name


def build(spec_file):
    cfg = flyvis.NetworkDir(ENS + '/000').config.network.to_dict()
    cfg['connectome']['file'] = spec_file
    return Network(**cfg)


def movie(reverse=False):
    m = torch.full((1, F, 1, N_HEX), 0.5)
    for t in range(F):
        start = int((N_HEX - 120) * t / max(F - 1, 1))
        m[0, t, 0, start:start + 120] = 1.0
    return torch.flip(m, dims=[1]) if reverse else m


FWD, BWD = movie(False), movie(True)


def dsi_of(net, mask):
    with torch.no_grad():
        a = net.simulate(FWD, DT)[0].numpy()[-10:].mean(0)[mask]
        b = net.simulate(BWD, DT)[0].numpy()[-10:].mean(0)[mask]
    return float(np.abs((a - b) / (np.abs(a) + np.abs(b) + 1e-9)).mean())


def load_keep(net, ck):
    own = net.state_dict()['edges_syn_count'].clone()
    net.load_state_dict(ck, strict=True)
    with torch.no_grad():
        net.state_dict()['edges_syn_count'].copy_(own)
    assert torch.equal(net.state_dict()['edges_syn_count'], own)
    return net


ARMS = [
    ('real', None),
    ('gain_R', lambda s, t: PHOTO(s) and (LAMINA(t) or T4(t) or T5(t))),
    ('gain_L', lambda s, t: LAMINA(s) and not PHOTO(t)),
    ('gain_T4', lambda s, t: T4(t)),
    ('gain_T5', lambda s, t: T5(t)),
    ('gain_all', lambda s, t: True),
]


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', '6')))
    t0 = time.time()
    base = load_spec(BASE)

    ens = EnsembleView(ENS)
    cks = [torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                      weights_only=False)['network'] for i in MODELS]

    all_rows = []
    for seed in SEEDS:
        specs, meta = {}, {}
        for tag, pred in ARMS:
            if pred is None:
                specs[tag] = BASE
                meta[tag] = {'shuffled_edges': 0, 'truly_moved': 0}
                continue
            spec, n_e, n_m = shuffle_edges(base, pred, seed=seed)
            name = 'fib25-fib19_v2.2_loc_s%d_%s.json' % (seed, tag)
            specs[tag] = write_spec(spec, name)
            meta[tag] = {'shuffled_edges': n_e, 'truly_moved': n_m}
        print('[seed %d] specs written' % seed, flush=True)

        rows = []
        for tag, _ in ARMS:
            net = build(specs[tag])
            types = net.connectome.nodes.to_df()['type'].values
            masks = {t: np.isin(types, [t]) for t in ('T4a', 'T4b', 'T4c', 'T4d')}
            vals = {t: [] for t in masks}
            for i, ck in enumerate(cks):
                load_keep(net, ck)
                for t, m in masks.items():
                    vals[t].append(dsi_of(net, m))
            row = {'shuffle_seed': seed, 'arm': tag, **meta[tag]}
            for t in vals:
                row[t] = round(float(np.mean(vals[t])), 4)
                row[t + '_per_model'] = [round(v, 4) for v in vals[t]]
            rows.append(row)
            print('[seed %d][arm] %-8s T4a %.4f  T4b %.4f  T4c %.4f  T4d %.4f  (%.0f s)'
                  % (seed, tag, row['T4a'], row['T4b'], row['T4c'], row['T4d'],
                     time.time() - t0), flush=True)

        real = next(r for r in rows if r['arm'] == 'real')
        for r in rows:
            r['T4a_drop_pct'] = round(100 * (r['T4a'] - real['T4a']) / real['T4a'], 2)
            r['T4b_drop_pct'] = round(100 * (r['T4b'] - real['T4b']) / real['T4b'], 2)
        all_rows.extend(rows)

    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump({'protocol': 'P1 120-hex bar, 20 frames, dt=1/50, last 10 frames',
                   'models': MODELS, 'seeds': SEEDS, 'rows': all_rows,
                   'elapsed_s': round(time.time() - t0, 1)}, f,
                  indent=1, ensure_ascii=False)

    print('\n=== 各臂 T4a 相对 real（按种子）===')
    for r in all_rows:
        print('  seed %d  %-8s T4a %+6.2f%%   T4b %+6.2f%%'
              % (r['shuffle_seed'], r['arm'], r['T4a_drop_pct'], r['T4b_drop_pct']))
    print('wrote', OUT)
    print('T13_OK')


if __name__ == '__main__':
    main()
