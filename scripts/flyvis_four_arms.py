"""四臂对照：预训练 / 随机参数 / 权重打乱 / 接线打乱。

统一口径：全屏闪光 → 每类平均 FRI → 与已知极性表的符号一致率。
接线打乱臂用 fib25-fib19_v2.2_graphrand.json 构建，未训练权重，
参数形状与预训练模型不同（734 vs 662），因此训练权重无法迁移——脚本里显式核对并记录。
"""
import os, io, json, time, copy
import numpy as np
import torch
from types import SimpleNamespace
from flyvis import EnsembleView
from flyvis.network import Network
from flyvis.analysis.flash_responses import groundtruth_utils

K = int(os.environ.get('K', 5))
ENS = os.environ.get('ENS', 'flow/0000')
GRAND = 'fib25-fib19_v2.2_graphrand.json'
N_HEX = 721
DT = 1 / 50
F = 50
KNOWN = {k: v for k, v in groundtruth_utils.polarity.items() if v != 0}


def screen(net, value):
    m = torch.full((1, F, 1, N_HEX), float(value))
    with torch.no_grad():
        st = net.fade_in_state(1.0, DT, m[:, 0])
        r = net.simulate(m, DT, initial_state=st)
    return r[0, -1].numpy()


def per_type_fri(net, types):
    on, off = screen(net, 1.0), screen(net, 0.0)
    fri = (on - off) / (np.abs(on) + np.abs(off) + 1e-9)
    return {t: float(fri[types == t].mean()) for t in np.unique(types)}


def sign_agreement(f):
    hits = tot = 0
    for t, known in KNOWN.items():
        if t not in f:
            continue
        tot += 1
        if abs(f[t]) < 1e-9:
            continue
        hits += int(np.sign(f[t]) == np.sign(known))
    return (hits / tot if tot else float('nan')), hits, tot


def balanced_acc(f):
    tp = fn = tn = fp = 0
    for t, known in KNOWN.items():
        if t not in f or abs(f[t]) < 1e-9:
            continue
        pred_pos = f[t] > 0
        if known > 0:
            tp += int(pred_pos); fn += int(not pred_pos)
        else:
            tn += int(not pred_pos); fp += int(pred_pos)
    tpr = tp / (tp + fn) if (tp + fn) else float('nan')
    tnr = tn / (tn + fp) if (tn + fp) else float('nan')
    return float((tpr + tnr) / 2)


def randomize_(net, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            if p.numel() > 1:
                m, s = float(p.mean()), float(p.std())
                p.copy_(torch.normal(m, max(s, 1e-3), size=p.shape, generator=g))


def shuffle_(net, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            if p.numel() > 1:
                v = p.flatten().clone()
                idx = torch.randperm(v.numel(), generator=g)
                p.copy_(v[idx].reshape(p.shape))


if __name__ == '__main__':
    t0 = time.time()
    ens = EnsembleView(ENS)
    rows = []

    for i in range(K):
        net = ens[i].network().recover()
        types = net.connectome.nodes.to_df()['type'].values
        r = {'model': i}
        f0 = per_type_fri(net, types)
        acc, h, t_ = sign_agreement(f0)
        r['trained'] = acc
        r['trained_bal'] = balanced_acc(f0)
        print('model %d trained       %.3f (%d/%d)' % (i, acc, h, t_))

        for tag, fn, seed in [('random', randomize_, 100 + i),
                              ('shuffled', shuffle_, 200 + i)]:
            alt = copy.deepcopy(net)
            fn(alt, seed)
            f1 = per_type_fri(alt, types)
            acc2, h2, t2 = sign_agreement(f1)
            r[tag] = acc2
            r[tag + '_bal'] = balanced_acc(f1)
            print('model %d %-13s %.3f (%d/%d)' % (i, tag, acc2, h2, t2))
        rows.append(r)

    # 接线打乱臂
    cfg = SimpleNamespace(type='ConnectomeFromAvgFilters', file=GRAND,
                          extent=15, n_syn_fill=1)
    net_g = Network(connectome=cfg)
    types_g = net_g.connectome.nodes.to_df()['type'].values
    n_trained = sum(p.numel() for p in ens[0].network().recover().parameters())
    n_graph = sum(p.numel() for p in net_g.parameters())
    print('\nparam count: trained=%d graph_random=%d  transferable=%s'
          % (n_trained, n_graph, n_trained == n_graph))

    graph_accs = []
    graph_bal = []
    for seed in range(K):
        alt = copy.deepcopy(net_g)
        randomize_(alt, seed)
        f2 = per_type_fri(alt, types_g)
        acc, h, t_ = sign_agreement(f2)
        graph_accs.append(acc)
        graph_bal.append(balanced_acc(f2))
        print('graph_random seed %d  %.3f (%d/%d)' % (seed, acc, h, t_))

    def agg(v):
        v = np.asarray(v, dtype=float)
        return float(np.nanmean(v)), float(np.nanstd(v, ddof=1))

    print('\n=== 四行对照表 (%d 已知类型) ===' % len(KNOWN))
    table = {}
    for k in ['trained', 'random', 'shuffled']:
        m, s = agg([x[k] for x in rows])
        table[k] = {'mean': m, 'std': s, 'n': len(rows)}
        print('  %-14s %.3f ± %.3f (n=%d)' % (k, m, s, len(rows)))
    m, s = agg(graph_accs)
    table['graph_random'] = {'mean': m, 'std': s, 'n': len(graph_accs)}
    print('  %-14s %.3f ± %.3f (n=%d, 未训练, 权重不可迁移)' % ('graph_random', m, s, len(graph_accs)))

    print('\n=== 平衡准确率（正负召回平均） ===')
    for k in ['trained', 'random', 'shuffled']:
        v = np.array([x.get(k + '_bal', np.nan) for x in rows], dtype=float)
        print('  %-14s %.3f ± %.3f' % (k, np.nanmean(v), np.nanstd(v, ddof=1)))
    gb = np.array(graph_bal, dtype=float)
    print('  %-14s %.3f ± %.3f' % ('graph_random', np.nanmean(gb), np.nanstd(gb, ddof=1)))

    with io.open('results/flyvis_four_arms.json', 'w', encoding='utf-8') as f:
        json.dump({'ensemble': ENS, 'n_known_types': len(KNOWN),
                   'rows': rows, 'graph_random_accs': graph_accs,
                   'table': table,
                   'balanced': {
                       k: {'mean': float(np.nanmean([x.get(k + '_bal', np.nan) for x in rows])),
                           'std': float(np.nanstd([x.get(k + '_bal', np.nan) for x in rows], ddof=1))}
                       for k in ['trained', 'random', 'shuffled']}
                   | {'graph_random': {'mean': float(np.nanmean(graph_bal)),
                                        'std': float(np.nanstd(graph_bal, ddof=1))}},
                   'note': 'graph_random uses untrained random weights; '
                           'trained weights not transferable (%d vs %d params)'
                           % (n_trained, n_graph)}, f, indent=2)
    print('\ntotal %.0f s' % (time.time() - t0))
    print('FOUR_ARMS_OK')
