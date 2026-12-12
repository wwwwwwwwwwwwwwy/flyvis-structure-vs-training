"""t11 加强：结构种子配对复现（回答"打乱结构后重训掉多少"到底是不是噪声）。

flyvis_t11_retrain.py 已经证明第四格可做（gate > 0.8，两臂同预算有学习曲线），
但它只有 1 个结构种子、eval 只有 32 条片（1 格 = 0.031），所以
"r2 终值 0.750 vs real 0.969（-0.219）"读不成效应。本脚本补这一块：

设计（严格配对）：
  - 结构：real（基准）+ retino s0 / s1 / s2 / s3（每种 = 边内 offsets 置换一种）
  - 数据流：所有臂共用同一条随机片序列（warm 用 rng(4242)，retrain 用 rng(5353)）
  - 读出初始化：所有臂共用 seed=0
  - 预算：warm ≤200 步（>0.8 停）、retrain 200 步、lr_head 2e-3、lr_net 2e-5
    —— 与主结果完全一致，唯一自由度 = 结构
  - 终点：除了 32 片曲线点，每臂在 96 片独立片集上再评一次（低方差端点）

产出 results/_t11_multiseed.json；再由 --merge 合并进
results/flyvis_retrain_two_arms.json 的 structure_seed_replication 段。
"""
import io, os, sys, json, time, platform

# 先固定"与主结果完全一致"的预算，再 import，避免误用 flyvis_t11_retrain 里的脚本默认值。
os.environ.setdefault('ARM_STEPS', '200')      # 主结果：200 步
os.environ.setdefault('LR_NET', '2e-5')        # 主结果：2e-5
os.environ.setdefault('ARM_EVAL_EVERY', '50')  # 主结果：每 50 步评一次

import numpy as np
import torch

import flyvis_t11_retrain as T

OUT_MS = os.environ.get('OUT_MS', 'results/_t11_multiseed.json')
SPECS = [('real', T.BASE), ('s0', 'fib25-fib19_v2.2_retino_s0.json'),
         ('s1', 'fib25-fib19_v2.2_retino_s1.json'),
         ('s2', 'fib25-fib19_v2.2_retino_s2.json'),
         ('s3', 'fib25-fib19_v2.2_retino_s3.json')]

N_EXT = int(os.environ.get('N_EXT', 96))
EV_SEED = 20260111
EXT_SEED = 777001
WARM_STREAM = 4242
RETRAIN_STREAM = 5353
GATE_REPRO_MAX = int(os.environ.get('GATE_REPRO_MAX', 100))


def one_arm(tag, spec, ck_state, masks, ev, ev_y, cal, ext, ext_y, base_sd=None, do_gate=False):
    net = T.build(spec)
    T.load_transfer(net, ck_state)          # 官方权重整体载入，syn_count 换回本结构自己的
    sd = net.state_dict()
    t0 = time.time()
    mu, sdn, _ = T.calibrate(net, masks, cal)

    gate = None
    if do_gate:                              # 只用真实结构跑：任务可学证明的独立复现
        g, _ = T.head_only(net, masks, mu, sdn, ev, ev_y,
                           np.random.default_rng(WARM_STREAM), 'gate_repro',
                           GATE_REPRO_MAX, T.GATE_EVAL_EVERY)
        gate = g

    w, head = T.head_only(net, masks, mu, sdn, ev, ev_y,
                          np.random.default_rng(WARM_STREAM), 'warm_' + tag,
                          T.WARM_MAX, T.WARM_EVAL_EVERY)
    acc0, loss0 = T.evaluate(net, head, masks, ext[:N_EXT], ext_y)
    a = T.retrain(net, head, masks, ev, ev_y,
                  np.random.default_rng(RETRAIN_STREAM), tag,
                  T.ARM_STEPS, T.ARM_EVAL_EVERY)
    acc1, loss1 = T.evaluate(net, head, masks, ext, ext_y)

    rec = {'tag': tag, 'spec': spec,
           'warm': w, 'retrain': a, 'gate_repro': gate,
           'ext_eval': {'n': len(ext),
                        'before_retrain_acc': acc0, 'before_retrain_loss': loss0,
                        'after_retrain_acc': acc1, 'after_retrain_loss': loss1,
                        'seed': EXT_SEED},
           'arm_s': round(time.time() - t0, 1)}
    if base_sd is not None:
        d = (base_sd['edges_syn_count'] - sd['edges_syn_count']).abs()
        rec['syn_count_vs_real'] = {'changed_entries': int((d > 1e-9).sum()),
                                    'numel': int(d.numel()),
                                    'max_abs_diff': float(d.max())}
    return rec


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', 8)))
    t_all = time.time()
    ck = torch.load(T.EnsembleView(T.ENS)[0].get_checkpoint('best'),
                    map_location='cpu', weights_only=False)
    ck_state = ck['network']

    net0 = T.build(T.BASE)
    T.load_transfer(net0, ck_state)
    base_sd = {k: v.detach().clone() for k, v in net0.state_dict().items()}
    types = net0.connectome.nodes.to_df()['type'].values
    masks = {t: np.flatnonzero(types == t) for t in T.T4}
    del net0

    ev = T.gen_specs(np.random.default_rng(EV_SEED), T.N_EVAL)
    ev_y = torch.tensor([1 if p else 0 for p, _, _ in ev])
    cal = T.gen_specs(np.random.default_rng(999), T.N_CALIB)
    ext = T.gen_specs(np.random.default_rng(EXT_SEED), N_EXT)
    ext_y = torch.tensor([1 if p else 0 for p, _, _ in ext])

    arms = []
    for tag, spec in SPECS:
        print('\n### arm %s  spec %s' % (tag, spec), flush=True)
        arms.append(one_arm(tag, spec, ck_state, masks, ev, ev_y, cal, ext, ext_y,
                            base_sd=base_sd, do_gate=(tag == 'real')))

    real = arms[0]
    ref = next((s for s in SPECS if s[1] == T.R2), ('s0', T.R2))
    rows = []
    for a in arms[1:]:
        rows.append({'tag': a['tag'], 'spec': a['spec'],
                     'warm_acc': a['warm']['final_acc'], 'warm_steps': a['warm']['steps_run'],
                     'retrain_final_acc': a['retrain']['final_acc'],
                     'retrain_best_acc': a['retrain']['best_acc'],
                     'ext_acc_after_retrain': a['ext_eval']['after_retrain_acc'],
                     'delta_final_vs_real': a['retrain']['final_acc'] - real['retrain']['final_acc'],
                     'delta_ext_vs_real': a['ext_eval']['after_retrain_acc'] - real['ext_eval']['after_retrain_acc'],
                     'syn_count_changed_entries': a['syn_count_vs_real']['changed_entries']})
    d_fin = [r['delta_final_vs_real'] for r in rows]
    d_ext = [r['delta_ext_vs_real'] for r in rows]
    budget_ok = bool(T.ARM_STEPS == 200 and abs(T.LR_NET - 2e-5) < 1e-15
                     and T.ARM_EVAL_EVERY == 50)
    if not budget_ok:
        print('WARNING: 预算与主结果不一致（ARM_STEPS=%d LR_NET=%g EVAL=%d）'
              % (T.ARM_STEPS, T.LR_NET, T.ARM_EVAL_EVERY), flush=True)
    out = {
        'status': 'ok',
        'purpose': '结构种子配对复现：把 t11 的单种子 -0.219 换成分布',
        'design': {'paired': True, 'same_movie_stream': True, 'same_head_init': True,
                   'budget_matches_main_result': budget_ok,
                   'main_result_budget': {'arm_steps': 200, 'lr_net': 2e-5,
                                          'lr_head': 2e-3, 'arm_eval_every': 50},
                   'movie_stream_seeds': {'warm': WARM_STREAM, 'retrain': RETRAIN_STREAM},
                   'eval': {'curve_n': T.N_EVAL, 'curve_seed': EV_SEED,
                            'ext_n': N_EXT, 'ext_seed': EXT_SEED},
                   'budget': {'warm_max': T.WARM_MAX, 'retrain_steps': T.ARM_STEPS,
                              'lr_head': T.LR_HEAD, 'lr_net': T.LR_NET,
                              'eval_every': {'warm': T.WARM_EVAL_EVERY,
                                             'retrain': T.ARM_EVAL_EVERY}}},
        'real': real,
        'structures': arms[1:],
        'table': rows,
        'summary': {
            'n_structures': len(rows),
            'structure_tag_used_in_main_result': ref[0],
            'real': {'retrain_final_acc': real['retrain']['final_acc'],
                     'retrain_best_acc': real['retrain']['best_acc'],
                     'ext_acc': real['ext_eval']['after_retrain_acc']},
            'delta_final': {'mean': float(np.mean(d_fin)), 'min': float(np.min(d_fin)),
                            'max': float(np.max(d_fin)), 'values': d_fin,
                            'n_at_or_above_real': int(sum(1 for x in d_fin if x >= 0))},
            'delta_ext': {'mean': float(np.mean(d_ext)), 'min': float(np.min(d_ext)),
                          'max': float(np.max(d_ext)), 'values': d_ext,
                          'n_at_or_above_real': int(sum(1 for x in d_ext if x >= 0))},
            'ext_resolution': 1.0 / N_EXT,
        },
        'machine': {'python': platform.python_version(), 'torch': torch.__version__,
                    'threads': torch.get_num_threads(), 'total_s': round(time.time() - t_all, 1)},
        'limits': [
            '结构种子只有 4 个（s0-s3），每臂单读出初始化；给的是区间不是置信区间。',
            'warm 阶段仍是"官方权重暖启动"，不是从零初始化。',
            'r2 只打乱边内 offsets（n_syn 配到哪个位移），不动类型级接线。',
        ],
    }
    os.makedirs(os.path.dirname(OUT_MS) or '.', exist_ok=True)
    with io.open(OUT_MS, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print('\n=== 多结构种子汇总 ===')
    for r in rows:
        print('  %-3s warm %.3f(%d)  retrain final %.3f best %.3f  ext96 %.3f  Δfinal %+0.3f  Δext %+0.3f'
              % (r['tag'], r['warm_acc'], r['warm_steps'], r['retrain_final_acc'],
                 r['retrain_best_acc'], r['ext_acc_after_retrain'],
                 r['delta_final_vs_real'], r['delta_ext_vs_real']))
    s = out['summary']
    print('  real: final %.3f ext96 %.3f' % (s['real']['retrain_final_acc'], s['real']['ext_acc']))
    print('  Δfinal mean %+.3f  range [%+.3f, %+.3f]  n>=0: %d/%d'
          % (s['delta_final']['mean'], s['delta_final']['min'], s['delta_final']['max'],
             s['delta_final']['n_at_or_above_real'], s['n_structures']))
    print('  Δext96 mean %+.3f  range [%+.3f, %+.3f]  n>=0: %d/%d'
          % (s['delta_ext']['mean'], s['delta_ext']['min'], s['delta_ext']['max'],
             s['delta_ext']['n_at_or_above_real'], s['n_structures']))
    print('wrote %s (%.0f s)' % (OUT_MS, time.time() - t_all))
    print('T11_MULTISEED_OK')


def merge():
    """把多结构种子结果并进主结果，主结果其余字段不动。"""
    main_path = 'results/flyvis_retrain_two_arms.json'
    with io.open(OUT_MS, encoding='utf-8') as f:
        ms = json.load(f)
    with io.open(main_path, encoding='utf-8') as f:
        d = json.load(f)
    ms_machine = ms.pop('machine')

    # 预算敏感性：另一次同设计但 lr_net 5e-5 / 300 步的复现（方向是否一致）
    superseded = 'results/_t11_multiseed_superseded_lr5e5_300step.json'
    if os.path.exists(superseded):
        with io.open(superseded, encoding='utf-8') as f:
            old = json.load(f)
        ms['budget_sensitivity_check'] = {
            'file': superseded,
            'budget': old['design']['budget'],
            'real_ext96': old['summary']['real']['ext_acc'],
            'delta_ext': old['summary']['delta_ext'],
            'n_at_or_above_real': old['summary']['delta_ext']['n_at_or_above_real'],
            'note': ('同设计、不同预算（lr_net 5e-5、300 步）下 Δext 仍是负的（均值 -0.073，'
                     '4/4 低于 real），但量级比规范预算（-0.010）大 7 倍：说明"打乱结构的劣势"'
                     '对预算敏感，预算越大真实结构反超越多，不能把两个预算的数混着报。'),
        }

    # 规格层审计（不跑网络）：每种打乱结构是不是"同一张图、只换位移配比"
    audit = 'results/_t11_structure_seed_spec_audit.json'
    if os.path.exists(audit):
        with io.open(audit, encoding='utf-8') as f:
            au = json.load(f)
        ms['spec_audit'] = {'file': audit, 'all_pass': au.get('all_pass'),
                            'per_structure': {k: {'pass': v['pass'],
                                                  'changed_syn_slots': v['changed_syn_slots'],
                                                  'total_syn_slots': v['total_syn_slots']}
                                              for k, v in au.get('structures', {}).items()},
                            'checked': '边数 / 类型对集合 / 每边位移长度 / 每边位移 (du,dv) 集合 / '
                                       '总突触数 / nodes 全同'}

    # 单次主结果 vs 复现里的 real 臂：同协议、不同随机流 → 直接量出单点噪声
    main_real = d.get('arms', {}).get('real', {}).get('final_acc')
    rep_real = ms['summary']['real']['retrain_final_acc']
    if main_real is not None:
        ms['single_run_noise'] = {
            'main_run_real_final_acc': main_real,
            'replication_real_final_acc': rep_real,
            'diff': rep_real - main_real,
            'why': ('同一协议、同一预训练模型，只换了训练片流的随机种子（主结果 rng seed 0，'
                    '复现 4242/5353），real 臂 32 片端点就差这么多。'
                    '所以主结果里 r2 的 -0.219 单点不能当效应量。'),
        }
    d['structure_seed_replication'] = ms
    # 主结果 limits 里"未做多种子分布"这句在补了复现段之后不再成立，改口径但不放宽其它限制
    lim = []
    for s in d.get('limits', []):
        if '单结构种子' in s:
            lim.append('主结果这一组（gate / warm-up / 两臂）仍是单结构种子（r2 = seed 0）、单预训练模型'
                       '（flow/0000/000）、单初始化种子、32 片 eval；但 structure_seed_replication 段已在'
                       '同预算下补到 4 个结构种子（s0-s3），并用 96 片独立片集做端点，单点差异现在有区间。'
                       '仍未覆盖：多初始化种子、多预训练模型（50 个里只用了 000）、s4-s9。')
        else:
            lim.append(s)
    d['limits'] = lim
    d['comparison']['structure_seed_replication'] = {
        'n_structures': ms['summary']['n_structures'],
        'delta_ext96_mean': ms['summary']['delta_ext']['mean'],
        'delta_ext96_range': [ms['summary']['delta_ext']['min'], ms['summary']['delta_ext']['max']],
        'n_at_or_above_real': ms['summary']['delta_ext']['n_at_or_above_real'],
        'ext_resolution': ms['summary']['ext_resolution'],
        'read_as': ('主结果里 r2 终值 0.750（-0.219）是 32 片 eval 的单点读数；'
                    '4 个结构种子的 96 片端点差在 %+0.3f 到 %+0.3f 之间，均值 %+0.3f。'
                    % (ms['summary']['delta_ext']['min'], ms['summary']['delta_ext']['max'],
                       ms['summary']['delta_ext']['mean'])),
    }
    d['comparison']['structure_seed_replication_runtime_s'] = ms_machine['total_s']
    with io.open(main_path, 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    print('merged ->', main_path)


if __name__ == '__main__':
    if '--merge' in sys.argv:
        merge()
    else:
        main()
