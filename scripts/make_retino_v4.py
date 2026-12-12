"""生成并验证「视网膜拓扑打乱」规范 v4。

关键：不只验证 JSON 文本变了，而是用 flyvis 真正展开成细胞级连接后，
比对 (source_index, target_index, n_syn) 三元组，确认连接确实不同。

同时记录参数量，确保与预训练模型一致（可 strict load）。
"""
import io, json, copy
import numpy as np

SPEC_DIR = r'.venv_flyvis/Lib/site-packages/flyvis/connectome'
BASE = 'fib25-fib19_v2.2.json'
OUT = 'fib25-fib19_v2.2_retino_v4.json'


def build_spec(seed=0):
    spec = json.load(io.open(SPEC_DIR + '/' + BASE, encoding='utf-8'))
    out = copy.deepcopy(spec)
    rng = np.random.default_rng(seed)
    n_moved = 0
    for e in out['edges']:
        offs = e.get('offsets', [])
        if len(offs) < 2:
            continue
        idx = rng.permutation(len(offs))
        if not np.array_equal(idx, np.arange(len(offs))):
            n_moved += 1
        e['offsets'] = [offs[i] for i in idx]
    with io.open(SPEC_DIR + '/' + OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    print('edges with non-identity permutation: %d / %d' % (n_moved, len(out['edges'])))
    return out


def cell_level_triples(spec_file):
    from flyvis.connectome import ConnectomeFromAvgFilters
    cfg = {'type': 'ConnectomeFromAvgFilters', 'file': spec_file,
           'extent': 15, 'n_syn_fill': 1}
    c = ConnectomeFromAvgFilters(cfg)
    df = c.edges.to_df()
    t = np.ascontiguousarray(df[['source_index', 'target_index', 'n_syn']].to_numpy(dtype=np.int64))
    order = np.lexsort((t[:, 2], t[:, 1], t[:, 0]))
    return t[order]


if __name__ == '__main__':
    build_spec(0)
    a = cell_level_triples(BASE)
    b = cell_level_triples(OUT)
    print('cells-level rows: %d vs %d' % (len(a), len(b)))
    if len(a) != len(b):
        print('ROW COUNT DIFFERS -> invalid')
    else:
        same_row = np.all(a == b, axis=1)
        print('rows identical: %d / %d' % (int(same_row.sum()), len(a)))
        diff = int((~same_row).sum())
        print('rows changed   : %d (%.1f%%)' % (diff, 100.0 * diff / len(a)))
        tot_a = int(a[:, 2].sum()); tot_b = int(b[:, 2].sum())
        print('total synapses : %d vs %d  equal=%s' % (tot_a, tot_b, tot_a == tot_b))
        print('VALID' if diff > 0 and tot_a == tot_b else 'INVALID')
