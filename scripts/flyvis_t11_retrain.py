"""t11 修复重训臂：让第四格（打乱结构 + 重新训练）真正可做。

三处修（每一处都有实测证据，见输出 JSON 的 fix_notes）：

1. 随机初始化训不动 → 改用官方预训练权重暖启动 + 先过一道"任务可学"门槛。
   旧版从随机初始化训 1500 步，两臂都停在 0.500（results/flyvis_train_two_arms.json）。
2. net.simulate() 不可微 → 训练改走 net(stimulus(), dt, state=st)。
   simulate() 内部套 simulation() 上下文，把全部参数 requires_grad 置 False，
   用它"训练"身体会静默失效（第一版本轮实测：参数漂移全部 0.0，只剩读出在学）。
   证据：results/flyvis_retrain_two_arms_headonly_superseded.json。
3. 冷读出 + 解冻身体同时训 → 坏梯度先把预训练解打烂（实测 eval loss 0.9 → 2.5，acc 掉回 0.5）。
   改成两段式：读出先用冻结身体训到 >0.8（warm-up），再解冻 734 个自由参数联合微调。

最终协议（两臂完全同构，唯一差别 = edges_syn_count）：
  gate   : 真实结构 + 官方权重 + 冻结身体 + 冷读出，只训读出，要求 eval acc > 0.8（任务可学证明）
  warm-up: 每臂用自己的身体、自己的 z-score、同一读出种子，冻结身体把读出训到 >0.8
  retrain: 解冻 nodes_bias / nodes_time_const / edges_syn_strength（734 个），lr_net 微调 S 步；
           edges_sign 与 edges_syn_count 全程冻结（结构在训练中不被改写，事后给出 ____=0 的漂移证据）

产出 results/flyvis_retrain_two_arms.json（含 gate / warm-up / retrain 三段学习曲线）。
"""
import io, json, os, time, copy, platform
import numpy as np
import torch
import torch.nn as nn
import flyvis
from flyvis import EnsembleView
from flyvis.network import Network

BASE = 'fib25-fib19_v2.2.json'
R2 = 'fib25-fib19_v2.2_retino_r2.json'
ENS = os.environ.get('ENS', 'flow/0000')
NET_DIR = ENS + '/000'
OUT = os.environ.get('OUT', 'results/flyvis_retrain_two_arms.json')

N_HEX, DT, F = 721, 1 / 50, 10
T4 = ['T4a', 'T4b', 'T4c', 'T4d']
WIDTHS = [40, 60, 80, 100, 120]

FREE_TENSORS = ('nodes_bias', 'nodes_time_const', 'edges_syn_strength')   # 734 个可训练量
FIXED_TENSORS = ('edges_sign', 'edges_syn_count')                         # 604 + 2355，训练中冻结

GATE_MAX = int(os.environ.get('GATE_MAX', 300))
WARM_MAX = int(os.environ.get('WARM_MAX', 200))
ARM_STEPS = int(os.environ.get('ARM_STEPS', 300))
THRESH = float(os.environ.get('GATE_STOP', 0.8))
GATE_EVAL_EVERY = int(os.environ.get('GATE_EVAL_EVERY', 25))
WARM_EVAL_EVERY = int(os.environ.get('WARM_EVAL_EVERY', 25))
ARM_EVAL_EVERY = int(os.environ.get('ARM_EVAL_EVERY', 75))
N_EVAL = int(os.environ.get('N_EVAL', 32))
N_CALIB = int(os.environ.get('N_CALIB', 64))
LR_HEAD = float(os.environ.get('LR_HEAD', 2e-3))
LR_NET = float(os.environ.get('LR_NET', 5e-5))
SEED = int(os.environ.get('SEED', 0))
THREADS = int(os.environ.get('THREADS', 0))


# ---------------- 网络 ----------------
def build(spec):
    cfg = flyvis.NetworkDir(NET_DIR).config.network.to_dict()
    cfg['connectome']['file'] = spec
    return Network(**cfg)


def load_transfer(net, ckpt_state, keep='edges_syn_count'):
    """整体 strict 加载预训练权重，再把结构派生量换回本网自己的值。"""
    own = net.state_dict()[keep].detach().clone()
    net.load_state_dict(ckpt_state, strict=True)
    with torch.no_grad():
        net.state_dict()[keep].copy_(own)
    return own


def set_trainable(net, trainable):
    for n, p in net.named_parameters():
        p.requires_grad_(bool(trainable) and n in FREE_TENSORS)


# ---------------- 刺激 / 特征 ----------------
def make_movie(pos, width, s0):
    m = torch.full((1, F, 1, N_HEX), 0.5)
    span = N_HEX - width
    for t in range(F):
        s = s0 + (span - s0) * t / max(F - 1, 1) if pos else s0 - s0 * t / max(F - 1, 1)
        s = max(0, min(int(s), N_HEX - width))
        m[0, t, 0, s:s + width] = 1.0
    return m


def batch_inputs(sp):
    return torch.cat([make_movie(p, w, s) for p, w, s in sp], dim=0)


def feats(resp, masks):
    return torch.cat([resp[:, :, masks[t]].mean(2) for t in T4], dim=1)


def gen_specs(rng, k):
    out = []
    for j in range(k):
        w = int(rng.choice(WIDTHS))
        s0 = int(rng.integers(0, N_HEX - w))
        out.append((bool(j % 2), w, s0))
    return out


def respond(net, x, grad):
    """grad=False 走 simulate()（纯推理，飞书内部会关掉梯度）；
    grad=True 走可微前向 net(stimulus(), dt, state=st)（与 flyvis 自带训练循环一致）。"""
    st = net.fade_in_state(1.0, DT, x[:, 0])
    if not grad:
        with torch.no_grad():
            return net.simulate(x, DT, initial_state=st)
    b, f = x.shape[:2]
    net.stimulus.zero(b, f)
    net.stimulus.add_input(x)
    return net(net.stimulus(), DT, state=st)


class Readout(nn.Module):
    """固定 z-score（校准集算出，不训练）+ 线性头。"""

    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer('mu', mu.clone())
        self.register_buffer('sd', sd.clone())
        self.lin = nn.Linear(mu.numel(), 2)

    def forward(self, x):
        return self.lin((x - self.mu) / self.sd)


def make_head(mu, sd, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    return Readout(mu, sd)


def featurize(net, masks, sp, chunk=8):
    outs = []
    for i in range(0, len(sp), chunk):
        r = respond(net, batch_inputs(sp[i:i + chunk]), False)
        outs.append(feats(r, masks).detach())
    return torch.cat(outs, dim=0)


def evaluate(net, head, masks, ev_specs, ev_y, chunk=8):
    f = featurize(net, masks, ev_specs, chunk)
    with torch.no_grad():
        logits = head(f)
        acc = float((logits.argmax(1) == ev_y).float().mean())
        loss = float(nn.functional.cross_entropy(logits, ev_y))
    return acc, loss


def calibrate(net, masks, cal):
    f = featurize(net, masks, cal)
    return f.mean(0, keepdim=True), f.std(0, keepdim=True).clamp_min(1e-6), f


# ---------------- 1) gate / 2) warm-up：冻结身体只训读出 ----------------
def head_only(net, masks, mu, sd, ev_specs, ev_y, rng, tag, max_steps, eval_every):
    head = make_head(mu, sd, SEED)
    set_trainable(net, False)
    opt = torch.optim.Adam(head.parameters(), lr=LR_HEAD)
    lossf = nn.CrossEntropyLoss()
    hist, t0, stop_step = [], time.time(), None
    for step in range(max_steps):
        if step % eval_every == 0:
            acc, l = evaluate(net, head, masks, ev_specs, ev_y)
            hist.append({'step': step, 'eval_acc': acc, 'eval_loss': l, 'sec': round(time.time() - t0, 1)})
            print('  [%s] step %4d eval acc %.3f loss %.4f (%.0f s)'
                  % (tag, step, acc, l, time.time() - t0), flush=True)
            if acc > THRESH and stop_step is None:
                stop_step = step
                break
        sp = gen_specs(rng, 2)
        xb = batch_inputs(sp)
        yb = torch.tensor([1 if p else 0 for p, _, _ in sp])
        r = respond(net, xb, False)
        opt.zero_grad()
        loss = lossf(head(feats(r, masks)), yb)
        loss.backward()
        opt.step()
    rep = {'tag': tag, 'steps_run': hist[-1]['step'], 'max_steps': max_steps,
           'lr_head': LR_HEAD, 'curve': hist, 'final_acc': hist[-1]['eval_acc'],
           'stop_step': stop_step, 'passed': bool(hist[-1]['eval_acc'] > THRESH),
           'total_s': round(time.time() - t0, 1)}
    return rep, head


# ---------------- 3) retrain：解冻 734 个自由参数联合微调 ----------------
def retrain(net, head, masks, ev_specs, ev_y, rng, tag, steps, eval_every):
    set_trainable(net, True)
    body = [p for n, p in net.named_parameters() if p.requires_grad]
    init = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.Adam([{'params': body, 'lr': LR_NET},
                            {'params': list(head.parameters()), 'lr': LR_HEAD}])
    lossf = nn.CrossEntropyLoss()
    acc0, l0 = evaluate(net, head, masks, ev_specs, ev_y)
    hist = [{'step': 0, 'eval_acc': acc0, 'eval_loss': l0, 'sec': 0.0}]
    print('  [%s] step    0 eval acc %.3f loss %.4f（解冻前）' % (tag, acc0, l0), flush=True)
    gnorm, t0 = {}, time.time()
    for step in range(1, steps + 1):
        sp = gen_specs(rng, 2)
        xb = batch_inputs(sp)
        yb = torch.tensor([1 if p else 0 for p, _, _ in sp])
        r = respond(net, xb, True)
        opt.zero_grad()
        loss = lossf(head(feats(r, masks)), yb)
        loss.backward()
        if step == 1:
            gnorm = {n: float(p.grad.norm()) for n, p in net.named_parameters() if p.grad is not None}
            print('  [%s] step 1 body grad norms: %s'
                  % (tag, {k: round(v, 4) for k, v in gnorm.items()}), flush=True)
        torch.nn.utils.clip_grad_norm_(body + list(head.parameters()), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            acc, l = evaluate(net, head, masks, ev_specs, ev_y)
            hist.append({'step': step, 'eval_acc': acc, 'eval_loss': l,
                         'train_loss': round(float(loss.item()), 5),
                         'sec': round(time.time() - t0, 1)})
            print('  [%s] step %4d eval acc %.3f loss %.4f train_loss %.4f (%.0f s)'
                  % (tag, step, acc, l, float(loss.item()), time.time() - t0), flush=True)
    drift = {k: float((v - init[k]).abs().max()) for k, v in net.state_dict().items()}
    set_trainable(net, False)
    return {'tag': tag, 'steps': steps, 'lr_net': LR_NET, 'lr_head': LR_HEAD,
            'curve': hist, 'final_acc': hist[-1]['eval_acc'],
            'best_acc': max(h['eval_acc'] for h in hist),
            'body_grad_norms_step1': gnorm,
            'body_grads_present': bool(gnorm) and any(v > 0 for v in gnorm.values()),
            'trained_tensors': list(FREE_TENSORS), 'fixed_tensors': list(FIXED_TENSORS),
            'net_drift_max_abs': drift,
            'structure_untouched': {k: drift[k] == 0.0 for k in FIXED_TENSORS},
            'total_s': round(time.time() - t0, 1),
            's_per_step': round((time.time() - t0) / max(steps, 1), 3)}


def main():
    if THREADS:
        torch.set_num_threads(THREADS)
    t_all = time.time()
    ens = EnsembleView(ENS)
    ck = torch.load(ens[0].get_checkpoint('best'), map_location='cpu', weights_only=False)
    ck_state = ck['network']

    net_r, net_s = build(BASE), build(R2)
    own_syn = load_transfer(net_s, ck_state)
    load_transfer(net_r, ck_state)
    sd_r, sd_s = net_r.state_dict(), net_s.state_dict()
    d_syn = (sd_r['edges_syn_count'] - sd_s['edges_syn_count']).abs()
    structure = {
        'specs': {'real': BASE, 'r2': R2},
        'n_params': {'real': sum(p.numel() for n, p in net_r.named_parameters()),
                     'r2': sum(p.numel() for n, p in net_s.named_parameters())},
        'trainable_whitelist': list(FREE_TENSORS),
        'n_trainable': sum(p.numel() for n, p in net_r.named_parameters() if n in FREE_TENSORS),
        'syn_count_changed_entries': int((d_syn > 1e-9).sum()),
        'syn_count_numel': int(d_syn.numel()),
        'syn_count_max_abs_diff': float(d_syn.max()),
        'syn_count_sum': {'real': float(sd_r['edges_syn_count'].sum()),
                          'r2': float(sd_s['edges_syn_count'].sum())},
        'r2_own_syn_count_sum': float(own_syn.sum()),
        'other_tensors_identical_to_real': {k: bool(torch.equal(sd_r[k], sd_s[k]))
                                            for k in ck_state if k != 'edges_syn_count'},
    }
    print('structure: %s' % json.dumps(structure, ensure_ascii=False)[:520], flush=True)

    types = net_r.connectome.nodes.to_df()['type'].values
    masks = {t: np.flatnonzero(types == t) for t in T4}
    print('T4 cells: %s' % {t: len(v) for t, v in masks.items()}, flush=True)

    ev = gen_specs(np.random.default_rng(20260111), N_EVAL)
    ev_y = torch.tensor([1 if p else 0 for p, _, _ in ev])
    cal = gen_specs(np.random.default_rng(999), N_CALIB)

    t_c = time.time()
    mu_r, sd_rn, f_cal_r = calibrate(net_r, masks, cal)
    mu_s, sd_sn, f_cal_s = calibrate(net_s, masks, cal)
    fcorr = float(np.corrcoef(f_cal_r.flatten().numpy(), f_cal_s.flatten().numpy())[0, 1])
    print('calibration %d movies %.0f s | real mean %.4f std %.4f | r2 mean %.4f std %.4f | '
          'feature corr %.4f | max|Δ| %.4f'
          % (N_CALIB, time.time() - t_c, float(f_cal_r.mean()), float(f_cal_r.std()),
             float(f_cal_s.mean()), float(f_cal_s.std()), fcorr,
             float((f_cal_r - f_cal_s).abs().max())), flush=True)

    rng = np.random.default_rng(SEED)
    print('[1] gate：真实结构 + 官方权重 + 冻结身体 + 冷读出（门槛 > %.2f）' % THRESH, flush=True)
    gate_rep, _ = head_only(net_r, masks, mu_r, sd_rn, ev, ev_y, rng, 'gate_real', GATE_MAX, GATE_EVAL_EVERY)
    if not gate_rep['passed']:
        with io.open(OUT, 'w', encoding='utf-8') as f:
            json.dump({'status': 'gate_failed', 'gate': gate_rep, 'structure_check': structure},
                      f, indent=2, ensure_ascii=False)
        print('GATE_FAILED acc %.3f -> %s' % (gate_rep['final_acc'], OUT), flush=True)
        return

    arms, warms = {}, {}
    for tag, net, mu, sdn in [('real', net_r, mu_r, sd_rn), ('r2', net_s, mu_s, sd_sn)]:
        print('[2] warm-up %s：冻结本臂身体，冷读出训到 > %.2f' % (tag, THRESH), flush=True)
        w, head = head_only(net, masks, mu, sdn, ev, ev_y, rng, 'warm_' + tag, WARM_MAX, WARM_EVAL_EVERY)
        warms[tag] = w
        print('[3] retrain %s：解冻 734 个自由参数，%d 步，lr_net %.1e' % (tag, ARM_STEPS, LR_NET), flush=True)
        arms[tag] = retrain(net, head, masks, ev, ev_y, rng, tag, ARM_STEPS, ARM_EVAL_EVERY)

    try:
        prior = json.load(io.open('results/flyvis_train_two_arms.json', encoding='utf-8'))
    except Exception as e:
        prior = {'read_error': str(e)}

    out = {
        'status': 'ok',
        'task': 't11 修复重训臂：第四格（打乱结构 + 重新训练）',
        'protocol': {
            'stimulus': '移动条 10 帧 dt=1/50 721 列 背景 0.5，条宽 %s，起点随机，一左一右成对' % WIDTHS,
            'feature': 'T4a-d 各亚型空间平均响应（4 x 10 = 40 维），空间平均抹掉位置信息',
            'readout': '固定 z-score（每臂用自己的身体在 %d 个校准样本上算，冻结）+ Linear(40 -> 2)，冷初始化 seed=%d'
                       % (N_CALIB, SEED),
            'optimizer': 'Adam, lr_head %.1e, lr_net %.1e, grad clip 1.0（按 body+head 联合范数）' % (LR_HEAD, LR_NET),
            'stage_gate': '真实结构 + 冻结身体 + 只训读出，eval acc > %.2f（上限 %d 步）' % (THRESH, GATE_MAX),
            'stage_warmup': '每臂自己的结构 + 冻结身体 + 冷读出（同种子），训到 > %.2f（上限 %d 步）' % (THRESH, WARM_MAX),
            'stage_retrain': '解冻 %s（734 个），与读出同训 %d 步；%s 全程冻结'
                             % (list(FREE_TENSORS), ARM_STEPS, list(FIXED_TENSORS)),
            'eval_movies': N_EVAL, 'eval_seed': 20260111,
            'eval_every': {'gate': GATE_EVAL_EVERY, 'warmup': WARM_EVAL_EVERY, 'retrain': ARM_EVAL_EVERY},
            'train_batch': 2, 'seed': SEED,
        },
        'structure_check': structure,
        'calibration': {'n': N_CALIB, 'seed': 999, 'per_arm': True,
                        'real': {'feature_mean': float(f_cal_r.mean()), 'feature_std': float(f_cal_r.std())},
                        'r2': {'feature_mean': float(f_cal_s.mean()), 'feature_std': float(f_cal_s.std())},
                        'feature_corr_real_vs_r2': fcorr,
                        'feature_max_abs_diff': float((f_cal_r - f_cal_s).abs().max())},
        'gate': gate_rep,
        'warmup': warms,
        'arms': arms,
        'comparison': {
            'gate_acc': gate_rep['final_acc'],
            'warmup_acc': {k: v['final_acc'] for k, v in warms.items()},
            'warmup_steps': {k: v['steps_run'] for k, v in warms.items()},
            'retrain_final_acc': {k: v['final_acc'] for k, v in arms.items()},
            'retrain_best_acc': {k: v['best_acc'] for k, v in arms.items()},
            'delta_r2_minus_real_final': arms['r2']['final_acc'] - arms['real']['final_acc'],
            'eval_resolution': 1.0 / N_EVAL,
            'delta_in_units_of_one_movie': (arms['r2']['final_acc'] - arms['real']['final_acc']) * N_EVAL,
            's_per_step': {k: v['s_per_step'] for k, v in arms.items()},
        },
        'prior_attempt_reference': {
            'file': 'results/flyvis_train_two_arms.json',
            'why': '旧版从随机初始化训 1500 步，两臂都停在 0.500（ln2）',
            'content': prior,
        },
        'fix_notes': {
            'fix_1_warm_start_and_gate': {
                'symptom': '旧版两臂从小随机初始化训 1500 步，都停在 0.500，第四格无法填',
                'fix': '官方预训练权重暖启动 + 先过 gate（冻结身体、只训读出、要求 >0.8）',
                'evidence': 'gate / warmup 两段曲线 + prior_attempt_reference',
            },
            'fix_2_simulate_not_differentiable': {
                'symptom': '第一版本轮实现在 net.simulate() 上训练，身体参数漂移全为 0.0，'
                           '"重训"退化成"冻结身体只训读出"',
                'cause': 'flyvis/network/network.py::simulate 在 with simulation(self) 内强制所有参数 '
                         'requires_grad=False（flyvis/utils/nn_utils.py::simulation），响应张量不带梯度',
                'fix': '训练改走可微前向 net(net.stimulus(), dt, state=st)；eval/gate 仍用 simulate()',
                'check': 'arms[*].body_grad_norms_step1 与 net_drift_max_abs',
                'superseded_run': 'results/flyvis_retrain_two_arms_headonly_superseded.json（drift 全 0）',
            },
            'fix_3_two_stage_training': {
                'symptom': '冷读出 + 同时解冻身体，坏梯度先打烂预训练解（实测 eval loss 0.9→2.5、acc 回到 0.500）',
                'fix': '两段式：冻结身体把读出征到 >0.8（warm-up），再解冻 734 个自由参数用 lr_net 微调',
                'check': 'warmup 曲线 + retrain 曲线的起点与走势',
            },
        },
        'machine': {'python': platform.python_version(), 'torch': torch.__version__,
                    'flyvis': flyvis.__version__, 'threads': torch.get_num_threads(),
                    'total_s': round(time.time() - t_all, 1)},
        'limits': [
            '两臂是"官方权重暖启动后继续训练"，不是从随机初始化重训；'
            '第四格回答"打乱结构后能不能被重新训练回同一水平"，不回答"打乱结构后从零能不能学会"。',
            'z-score 每臂各算一份（只看特征均值/方差，不看标签）；两臂共用 real 的尺度会让 r2 初始 '
            'loss 从 0.9 变成 6.2（实测），那是尺度错配，不是可学性差异。',
            'r2 只重配边内非零位移槽的 n_syn（1409/2355 组真变），不动 nodes_bias / time_const / '
            'syn_strength / edges_sign，也不覆盖类型级接线（那是 graphrand 臂）。',
            '任务仍是人工移动条二分类，不是 Sintel 自然光流；测的是"方向可分类性"，不是论文的 FRI/DSI。',
            '单结构种子（r2 = seed 0）、单预训练模型（flow/0000/000）、单初始化种子，未做多种子分布；'
            'eval 集只有 %d 条，一格 = %.3f，小于一格的差异不能读成效应。' % (N_EVAL, 1.0 / N_EVAL),
        ],
    }
    os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
    with io.open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print('\n=== 汇总 ===')
    print('  gate（真实结构, 冻结身体）  %.3f  用了 %d 步  通过=%s'
          % (gate_rep['final_acc'], gate_rep['steps_run'], gate_rep['passed']))
    for k in ('real', 'r2'):
        print('  %-4s warm-up %.3f (%d 步) → retrain %.3f (best %.3f) %s  %.0f s'
              % (k, warms[k]['final_acc'], warms[k]['steps_run'], arms[k]['final_acc'],
                 arms[k]['best_acc'], 'body_grads=YES' if arms[k]['body_grads_present'] else 'body_grads=NO',
                 arms[k]['total_s']))
    print('  delta r2-real = %+.3f（%.1f 个 eval 样本）'
          % (arms['r2']['final_acc'] - arms['real']['final_acc'],
             (arms['r2']['final_acc'] - arms['real']['final_acc']) * N_EVAL))
    print('  wrote %s  (%.0f s total)' % (OUT, time.time() - t_all))
    print('T11_RETRAIN_OK')


if __name__ == '__main__':
    main()
