"""细胞级校验：给定连接组规范文件，与基准规范逐边比对真实连接是否改变。

比对维度：
  1) 行数（(source_index,target_index) 非零连接条数）
  2) 每行的 n_syn（浮点，不截断）
  3) 总突触和
  4) 类型×位移 (src_type, tar_type, du, dv) 的分组和 —— 这才是进网络的 syn_count 张量

用法: python check_spec_diff.py <spec_file> [base_file]
"""
import sys
import io
import json
import numpy as np

SPEC_DIR = r'.venv_flyvis/Lib/site-packages/flyvis/connectome'


def edges_df(spec_file):
    from flyvis.connectome import ConnectomeFromAvgFilters
    cfg = {'type': 'ConnectomeFromAvgFilters', 'file': spec_file,
           'extent': 15, 'n_syn_fill': 1}
    return ConnectomeFromAvgFilters(cfg).edges.to_df()


def group_sums(df):
    g = df.groupby(['source_type', 'target_type', 'dv', 'du'], sort=True)['n_syn'].sum()
    return g


def main(spec, base='fib25-fib19_v2.2.json'):
    a = edges_df(base)
    b = edges_df(spec)
    print('spec = %s' % spec)
    print('rows: %d vs %d  equal=%s' % (len(a), len(b), len(a) == len(b)))

    ka = a.set_index(['source_index', 'target_index'])['n_syn']
    kb = b.set_index(['source_index', 'target_index'])['n_syn']
    ka = ka[~ka.index.duplicated()]
    kb = kb[~kb.index.duplicated()]
    common = ka.index.intersection(kb.index)
    only_a = len(ka.index.difference(kb.index))
    only_b = len(kb.index.difference(ka.index))
    d = (ka.loc[common] - kb.loc[common]).abs()
    print('cell pairs: common=%d only_base=%d only_new=%d' % (len(common), only_a, only_b))
    print('n_syn changed pairs: %d (%.2f%%)  max|diff|=%.6f' % (
        int((d > 1e-9).sum()), 100.0 * float((d > 1e-9).sum()) / max(1, len(common)), float(d.max())))
    print('total syn: %.6f vs %.6f  equal=%s' % (
        float(a['n_syn'].sum()), float(b['n_syn'].sum()),
        abs(float(a['n_syn'].sum()) - float(b['n_syn'].sum())) < 1e-6))

    ga = group_sums(a)
    gb = group_sums(b)
    idx = ga.index.union(gb.index)
    ga2 = ga.reindex(idx, fill_value=0.0)
    gb2 = gb.reindex(idx, fill_value=0.0)
    gd = (ga2 - gb2).abs()
    nch = int((gd > 1e-6).sum())
    print('type x offset groups: %d  changed=%d (%.1f%%)  max|diff|=%.4f' % (
        len(idx), nch, 100.0 * nch / max(1, len(idx)), float(gd.max())))
    print('VERDICT: %s' % ('REAL STRUCTURAL CHANGE' if (nch > 0 and only_a == 0 and only_b == 0) else 'NO REAL CHANGE / INVALID'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'fib25-fib19_v2.2.json')
