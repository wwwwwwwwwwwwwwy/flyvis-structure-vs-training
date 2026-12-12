"""t12：从零训练（不给任何预训练权重）——真实结构 vs r2 打乱结构，同预算配对。

与 t11 的区别：
  t11 = 官方权重暖启动后微调（回答"能不能补回来 / 学多快"）
  t12 = 随机初始化，只靠训练（回答"从零能不能学会 / 结构有没有帮助"）

复用 flyvis_t11_retrain 的任务、特征、读出、可微前向，避免两套实现。
  - 任务：移动条左右二分类，T4a-d 空间平均特征 (4 x F)
  - 可训练：nodes_bias / nodes_time_const / edges_syn_strength（734 个）+ 读出
  - 训练走可微前向 net(net.stimulus(), dt, state=st)，不用 simulate()

用法：
  MODE=pilot  先扫 lr，看有没有学习信号（不比较结构）
  MODE=main   固定 lr，跑 real / s0 / s1 三臂
"""
import io
import json
import os
import time

import numpy as np
import torch

import flyvis_t11_retrain as T

MODE = os.environ.get('MODE', 'pilot')
STEPS = int(os.environ.get('STEPS', '160' if MODE == 'pilot' else '400'))
LRS = [float(x) for x in os.environ.get('LRS', '2e-5,2e-4,1e-3').split(',')]
OUT = os.environ.get('OUT', 'results/flyvis_t12_fromscratch_%s.json' % MODE)
EV_SEED = 20260111
CAL_SEED = 20260112
TRAIN_STREAM = 909090

SPECS = [('real', T.BASE),
         ('s0', 'fib25-fib19_v2.2_retino_s0.json'),
         ('s1', 'fib25-fib19_v2.2_retino_s1.json')]


def make_sets():
    rng = np.random.default_rng(EV_SEED)
    ev = T.gen_specs(rng, T.N_EVAL)
    ev_y = torch.tensor([1 if p else 0 for p, _, _ in ev])
    cal = T.gen_specs(np.random.default_rng(CAL_SEED), T.N_CALIB)
    return ev, ev_y, cal


def run_arm(tag, spec, lr_net, steps, ev, ev_y, cal, seed=0):
    torch.manual_seed(seed)
    net = T.build(spec)                      # 随机初始化，不加载任何 ckpt
    masks = {t: np.flatnonzero(
        net.connectome.nodes.to_df()['type'].values == t) for t in T.T4}
    mu, sd, _ = T.calibrate(net, masks, cal)
    head = T.make_head(mu, sd, seed=seed)
    if MODE == 'headonly':
        # 身体完全冻结，只训读出：测"随机网络的特征里有没有可线性解码的方向信息"
        rep, _ = T.head_only(net, masks, mu, sd, ev, ev_y,
                             np.random.default_rng(TRAIN_STREAM), tag,
                             steps, T.WARM_EVAL_EVERY)
        rep['spec'] = spec
        rep['structure_seed'] = tag
        return rep
    old = T.LR_NET
    T.LR_NET = lr_net
    try:
        rep = T.retrain(net, head, masks, ev, ev_y,
                        np.random.default_rng(TRAIN_STREAM), tag, steps,
                        T.ARM_EVAL_EVERY)
    finally:
        T.LR_NET = old
    rep['spec'] = spec
    rep['structure_seed'] = tag
    return rep


def main():
    t0 = time.time()
    if T.THREADS:
        torch.set_num_threads(T.THREADS)
    ev, ev_y, cal = make_sets()
    print('[t12] mode=%s steps=%d lrs=%s n_eval=%d n_calib=%d'
          % (MODE, STEPS, LRS, T.N_EVAL, T.N_CALIB), flush=True)

    rows = []
    if MODE == 'pilot':
        for lr in LRS:
            tag = 'real_lr%.0e' % lr
            print('\n=== %s ===' % tag, flush=True)
            rows.append(run_arm(tag, T.BASE, lr, STEPS, ev, ev_y, cal))
    elif MODE == 'headonly':
        for tag, spec in SPECS[:2]:          # real vs s0 足够
            print('\n=== headonly %s ===' % tag, flush=True)
            rows.append(run_arm(tag, spec, LRS[0], STEPS, ev, ev_y, cal))
    else:
        lr = LRS[0]
        for tag, spec in SPECS:
            print('\n=== %s (lr_net=%.0e) ===' % (tag, lr), flush=True)
            rows.append(run_arm(tag, spec, lr, STEPS, ev, ev_y, cal))

    out = {'mode': MODE, 'steps': STEPS, 'lrs': LRS, 'n_eval': T.N_EVAL,
           'frame_count': T.F, 'task': 'moving bar left/right, T4 spatial-mean features',
           'init': 'random (no pretrained checkpoint loaded)',
           'rows': rows, 'elapsed_s': round(time.time() - t0, 1)}
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    print('\n=== summary ===')
    for r in rows:
        print('  %-16s final %.3f  best %.3f  %.1f s (%.2f s/step)'
              % (r['tag'], r['final_acc'], r['best_acc'], r['total_s'], r['s_per_step']))
    print('wrote', OUT)
    print('T12_OK')


if __name__ == '__main__':
    main()
