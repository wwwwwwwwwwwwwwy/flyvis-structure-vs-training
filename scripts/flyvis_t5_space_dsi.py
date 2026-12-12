"""t5: 空间分辨的方向选择性 —— per-subtype x per-hex-column DSI（移动条，不用全屏闪光）。

替代口径：不再把每类平均成一个 FRI，而是在 721 个六边形列上逐列算
「右移条 vs 左移条」的响应差（DSI），得到 per-type x per-column 的 DSI 图 + 分布统计；
另跑一条竖直轴（下移 vs 上移）作对照，用来判断某个亚型的低 DSI 是「不方向选择」
还是「调谐轴不在水平方向」。

读出为什么是「带符号的最大幅度偏移」而不是「整流后的峰值」（实测决定，见 spec 文档）：
L1/L2 被亮条抑制，条在场时最大偏移是负的（近似峰值 ≈ 1e-4）。先整流再取峰值时分母趋零，
L1 会算出 DSI = -0.89、100% 的列 |DSI| > 0.5 的假阳性。改用带符号最大幅度偏移后
L1 = +0.013、L2 = +0.048、R1 = +0.006（全部 0% 列过阈），T4 的方向选择性不受影响。

所有口径写死在下面 PROTOCOL 段（环境变量可覆盖，覆盖后的值写进输出 json）。
规范文本见 results/space_metric_spec.md。

运行（在 D:\\Projects\\flywire-brain 下）：
    $env:FLYVIS_ROOT_DIR='D:\\Projects\\flywire-brain\\flyvis_data'
    .\\.venv_flyvis\\Scripts\\python.exe flyvis_t5_space_dsi.py

输出：
    results/flyvis_t5_space_dsi.json          全部数值（含 721x4 DSI 数组）
    results/flyvis_t5_space_dsi_columns.csv   长表 arm,type,axis,u,v,dsi,...
    results/flyvis_t5_space_dsi.png           per-type 地图 + 分布 + 统计面板
"""
import io
import json
import os
import time
import warnings

import numpy as np
import torch

t_start = time.time()

import flyvis
from flyvis import EnsembleView
from flyvis.datasets.moving_bar import MovingBar
from flyvis.network import Network
from flyvis.utils import hex_utils as hx

# ============================ PROTOCOL（写死） ============================
ENS = os.environ.get('T5_ENS', 'flow/0000')
NET_DIR = os.environ.get('T5_NET_DIR', ENS + '/000')
K_MODELS = int(os.environ.get('T5_K', 5))          # 用几个预训练模型（1..50）
SEED_RANDOM = int(os.environ.get('T5_SEED', 0))    # 随机权重对照臂种子
RUN_RANDOM = os.environ.get('T5_ARM', 'both') != 'trained'

EXT = 15                # 六边形晶格半径 -> 1+3*15*16 = 721 列
N_HEX = 721
DT = 1.0 / 200.0        # 时间步（s），与网络训练口径一致

# --- 刺激：一根窄的直条横扫全视野（horizontal=竖直条左右扫，vertical=水平条上下扫）
STIM = dict(
    width=2,             # 条宽 half-ommatidia：2 * 2.25 deg = 4.5 deg
    height=80,           # 条长 80 * 2.25 deg = 180 deg，覆盖整个垂直/水平视野
    intensity=1.0,       # 条亮度
    bg_intensity=0.5,    # 背景亮度（MovingBar 内部固定 0.5）
    speed=float(os.environ.get('T5_SPEED', 25.0)),  # half-omm/s -> 145 deg/s
    offsets=(-40, 41),   # half-omm，-40..40 -> +-90 deg，扫过全部 31 个横向/纵向位置
    t_pre=1.0,           # 条进场前灰屏时长（s），同时是基线窗口（flyvis 默认 1.0）
    t_post=0.3,          # 条离场后时长（s）
    post_pad_mode='value',
    led_width_deg=2.25,
    omm_width_deg=5.8,
)
# MovingBar 的 angle -> 运动方向。方向符号在运行时用刺激质心实测校验并写进 json。
AXES = {
    'horizontal': {'pos': 0, 'neg': 180},   # pos = 沿 +v（图像右侧方向）
    'vertical': {'pos': 270, 'neg': 90},    # pos = 沿 +u，neg = 沿 -u（实测校验）
}
PRIMARY_AXIS = 'horizontal'

# --- 读出：条在场窗口 [t_pre, t_pre+t_stim) 内
#     dev(t) = resp(t) - mean(resp over pre-stim window)     # 逐列减基线
#     primary  : 取 |dev| 最大的那一帧的带符号值（max-abs，不整流）
#     sensitivity: peak_rectified = clip(max dev, 0) ; window_mean = mean dev
READOUT = dict(window='bar_on', baseline='pre_stim',
               primary='max_abs_signed',
               sensitivity=('peak_rectified', 'window_mean'))

EPS = 1e-9
DSI_FORMULA = '(R_pos - R_neg) / (|R_pos| + |R_neg| + 1e-9)'
SILENT_ABS = 1e-3       # 绝对静默下限
NOISE_K = 3.0           # 相对下限：3 x 空白运行的噪声 p95
LOW_AMP_FRAC = 0.05     # 幅度低于同臂最强 T4 的 5% -> low_amplitude（DSI 不可信）

TYPES = ('T4a', 'T4b', 'T4c', 'T4d')
CONTROLS = ('L1', 'L2', 'R1')   # 负对照：非方向选择性的感光/层状/光感受细胞

N_PERM = 1000
OUT_JSON = os.environ.get('T5_OUT_JSON', 'results/flyvis_t5_space_dsi.json')
OUT_CSV = os.environ.get('T5_OUT_CSV', 'results/flyvis_t5_space_dsi_columns.csv')
OUT_PNG = os.environ.get('T5_OUT_PNG', 'results/flyvis_t5_space_dsi.png')
# =========================================================================

U, V = hx.get_hex_coords(EXT)     # 顺序即刺激数组顺序：u 升序，同 u 内 v 升序
assert len(U) == N_HEX
HEX_UV = [(int(a), int(b)) for a, b in zip(U, V)]
HEX_POS = {k: i for i, k in enumerate(HEX_UV)}
NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
RING = np.maximum.reduce([np.abs(U), np.abs(V), np.abs(U + V)]).astype(int)
INTERIOR = RING <= 12          # 去掉最外 3 圈：边缘列条只能部分进场，响应本身就偏
AGGS = {}    # {arm: {type: {axis: agg}}}，只给作图用


# ------------------------------------------------------------------ 刺激
def build_axis(axis):
    """构建某条轴的两条反向移动条电影。"""
    ang = AXES[axis]
    t0 = time.time()
    mb = MovingBar(angles=[ang['pos'], ang['neg']],
                   widths=[STIM['width']], intensities=[STIM['intensity']],
                   speeds=[STIM['speed']], height=STIM['height'],
                   offsets=STIM['offsets'], dt=DT, t_pre=STIM['t_pre'],
                   t_post=STIM['t_post'], post_pad_mode=STIM['post_pad_mode'])
    t_stim = float(mb.arg_df['t_stim'].iloc[0])
    movies = {}
    for key in ('pos', 'neg'):
        s = mb.get(angle=ang[key], width=STIM['width'],
                   intensity=STIM['intensity'], speed=STIM['speed'])
        movies[key] = s.reshape(s.shape[0], N_HEX).numpy().astype(np.float32)
    n = movies['pos'].shape[0]
    f_on = int(round(STIM['t_pre'] / DT))
    f_off = min(int(round((STIM['t_pre'] + t_stim) / DT)), n - 1)
    movies['blank'] = np.full_like(movies['pos'], STIM['bg_intensity'])

    # 方向符号实测：用亮度质心沿该轴走的方向确认 pos/neg 命名
    if axis == 'horizontal':
        coord = V.astype(float)
    else:
        coord = U.astype(float)
    drift = {}
    for key in ('pos', 'neg'):
        w = np.clip(movies[key][f_on:f_off] - STIM['bg_intensity'], 0, None)
        tot = w.sum(1)
        ok = tot > 0
        c = (w * coord[None, :]).sum(1)[ok] / tot[ok]
        drift[key] = float(c[-1] - c[0])

    meta = dict(axis=axis, angles_deg=ang, n_frames=int(n), f_pre=int(f_on),
                f_on=int(f_on), f_off=int(f_off), t_stim_s=round(t_stim, 6),
                bar_speed_deg_s=round(STIM['speed'] * STIM['omm_width_deg'], 3),
                bar_width_deg=STIM['width'] * STIM['led_width_deg'],
                bar_length_deg=STIM['height'] * STIM['led_width_deg'],
                build_s=round(time.time() - t0, 1),
                centroid_drift=drift,
                columns_covered={k: int((movies[k] > STIM['bg_intensity'] + 0.25)
                                        .any(0).sum()) for k in ('pos', 'neg')})
    meta['pre_window_max_abs_diff'] = float(
        np.abs(movies['pos'][:f_on] - movies['neg'][:f_on]).max())
    meta['lr_time_reversal_max_abs_diff'] = float(
        np.abs(movies['pos'][f_on:f_off] - movies['neg'][::-1][f_on:f_off]).max())
    return movies, meta


# ------------------------------------------------------- 列映射 / 网格统计
def reduce_to_columns(node_values, hex_idx):
    """node 值 -> 721 列数组（同列多节点取均值，缺失列 nan）。"""
    s = np.zeros(N_HEX); c = np.zeros(N_HEX)
    np.add.at(s, hex_idx, node_values)
    np.add.at(c, hex_idx, np.ones_like(node_values))
    out = np.full(N_HEX, np.nan)
    m = c > 0
    out[m] = s[m] / c[m]
    return out


def moran_i(values):
    ok = np.isfinite(values)
    idx_ok = np.where(ok)[0]
    pos_of = {HEX_UV[i]: i for i in idx_ok}
    x = np.where(ok, values, 0.0)
    z = np.where(ok, x - x[ok].mean(), 0.0)
    n = int(ok.sum())
    if n < 4:
        return float('nan'), float('nan')

    def stat(zz):
        num, wsum = 0.0, 0
        for i in idx_ok:
            a, b = HEX_UV[i]
            for da, db in NEIGHBORS:
                j = pos_of.get((a + da, b + db))
                if j is not None:
                    num += zz[i] * zz[j]
                    wsum += 1
        den = float((zz[idx_ok] ** 2).sum())
        return float('nan') if (den <= 0 or wsum == 0) else (n / wsum) * num / den

    I = stat(z)
    rng = np.random.default_rng(0)
    cnt = 0
    for _ in range(N_PERM):
        zp = np.full(N_HEX, 0.0)
        zp[idx_ok] = rng.permutation(z[idx_ok])
        if stat(zp) >= I:
            cnt += 1
    return float(I), float((1.0 + cnt) / (N_PERM + 1.0))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float('nan'), float('nan')
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    n = int(ok.sum())
    try:
        from scipy.stats import t as tdist
        tval = rho * np.sqrt((n - 2) / max(1 - rho ** 2, 1e-30))
        p = float(2 * (1 - tdist.cdf(abs(tval), n - 2)))
    except Exception:
        p = float('nan')
    return rho, p


def binom_p(k, n):
    try:
        from scipy.stats import binomtest
        return float(binomtest(int(k), int(n), 0.5).pvalue)
    except Exception:
        return float('nan')


def ttest_p_vs_0(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if x.size < 2:
        return float('nan')
    try:
        from scipy.stats import ttest_1samp
        return float(ttest_1samp(x, 0.0).pvalue)
    except Exception:
        return float('nan')


# ------------------------------------------------------------- 仿真与读出
def simulate(net, movie):
    m = torch.from_numpy(np.asarray(movie)).float()[None, :, None, :]
    with torch.no_grad():
        st = net.fade_in_state(1.0, DT, m[:, 0])
        return net.simulate(m, DT, initial_state=st)[0].numpy()


def dev_of(net, movie, meta, nodes):
    """一次运行 -> 基线减除后的窗口时间过程 (T_on, n_nodes)。"""
    resp = simulate(net, movie)
    sub = resp[:, nodes]
    dev = np.ascontiguousarray(
        sub[meta['f_on']:meta['f_off']] - sub[:meta['f_pre']].mean(0)[None, :])
    del resp, sub
    return dev


def highpass(x, w=21):
    """去掉慢漂移：减去 w 帧滑动平均（保留快于 ~1/(w*dt) = 9.5 Hz 的成分）。"""
    k = np.ones(w, dtype=np.float64) / w
    sm = np.apply_along_axis(lambda v: np.convolve(v, k, mode='same'), 0,
                             np.asarray(x, np.float64))
    return x - sm


def deviations(net, movies, meta, nodes, blank=None):
    """pos / neg 的空白运行减除后时间过程；blank 只算一次可复用。"""
    if blank is None:
        blank = dev_of(net, movies['blank'], meta, nodes)
    out = {'blank': blank,
           'blank_dev_p95': float(np.percentile(np.abs(blank), 95)),
           'blank_hp_p95': float(np.percentile(np.abs(highpass(blank)), 95))}
    for key in ('pos', 'neg'):
        out[key] = dev_of(net, movies[key], meta, nodes) - blank
    return out


def readout_variants(dev):
    n = dev.shape[1]
    pick = np.abs(dev).argmax(0)
    return {'max_abs_signed': dev[pick, np.arange(n)],
            'peak_rectified': np.clip(dev.max(0), 0.0, None),
            'window_mean': dev.mean(0),
            'latency': pick.astype(float)}


def per_type_columns(devs, hex_idx, meta):
    """一种类型的一次运行 -> 721 列的各口径响应、DSI、噪声、潜伏期。"""
    R = readout_variants(devs['pos'])
    L = readout_variants(devs['neg'])
    B = readout_variants(devs['blank'])
    out = {}
    for mode in ('max_abs_signed', 'peak_rectified', 'window_mean'):
        rr = reduce_to_columns(R[mode], hex_idx)
        ll = reduce_to_columns(L[mode], hex_idx)
        r0, l0 = np.nan_to_num(rr), np.nan_to_num(ll)
        out[mode] = dict(r_pos=rr, r_neg=ll,
                         dsi=(r0 - l0) / (np.abs(r0) + np.abs(l0) + EPS))
    # 噪声：空白运行的高通幅度 p95（去漂移），不是原始幅度 -> 不会把慢漂移当噪声
    out['noise'] = reduce_to_columns(np.abs(highpass(devs['blank'])).max(0), hex_idx)
    out['lat_pos'] = reduce_to_columns(R['latency'] + meta['f_on'], hex_idx)
    out['lat_neg'] = reduce_to_columns(L['latency'] + meta['f_on'], hex_idx)
    return out


def nanmean0(x):
    x = np.asarray(x, float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(x, 0) if np.isfinite(x).any() else np.full(x.shape[1], np.nan)


def aggregate(per_model, mode, floor, mask=None):
    d = np.stack([p[mode]['dsi'] for p in per_model], 0)
    rp = nanmean0(np.stack([p[mode]['r_pos'] for p in per_model], 0))
    rn = nanmean0(np.stack([p[mode]['r_neg'] for p in per_model], 0))
    silent = (np.maximum(np.abs(np.nan_to_num(rp)),
                         np.abs(np.nan_to_num(rn))) < floor) if mask is None else mask
    d = np.where(silent[None, :], np.nan, d)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        dsi = np.nanmean(d, 0) if np.isfinite(d).any() else np.full(N_HEX, np.nan)
        dsi_sd = (np.nanstd(d, 0, ddof=1) if (d.shape[0] > 1 and np.isfinite(d).any())
                  else np.zeros(N_HEX))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        frac_right = np.nanmean(np.where(np.isfinite(d), (d > 0).astype(float), np.nan), 0)
    return dict(dsi=dsi, dsi_sd=dsi_sd, frac_models_right=frac_right,
                r_pos=rp, r_neg=rn, silent=silent,
                lat_pos=nanmean0(np.stack([p['lat_pos'] for p in per_model], 0)),
                lat_neg=nanmean0(np.stack([p['lat_neg'] for p in per_model], 0)))


def type_stats(agg, noise, models_axis_dsi):
    d = agg['dsi']
    ok = np.isfinite(d)
    n = int(ok.sum())
    nz = noise[np.isfinite(noise)]
    st = dict(n_columns=N_HEX, n_valid=n, n_silent=int(N_HEX - n),
              noise_p95=float(np.percentile(nz, 95)) if nz.size else None,
              noise_floor=float(max(SILENT_ABS, NOISE_K * np.percentile(nz, 95)))
              if nz.size else SILENT_ABS,
              peak_p50=float(np.percentile(np.abs(np.nan_to_num(agg['r_pos'])), 50)),
              peak_p50_neg=float(np.percentile(np.abs(np.nan_to_num(agg['r_neg'])), 50)))
    if models_axis_dsi:
        md = np.asarray(models_axis_dsi, float)
        st['model_mean_dsi'] = [round(float(x), 4) for x in md]
        st['model_mean_dsi_mean'] = float(np.nanmean(md))
        st['model_mean_dsi_sd'] = (float(np.nanstd(md, ddof=1)) if md.size > 1 else 0.0)
        st['model_p_vs_0'] = ttest_p_vs_0(md)
        signs = np.sign(np.nan_to_num(md))
        maj = 1 if (signs > 0).sum() >= (signs < 0).sum() else -1
        st['n_models_majority_sign'] = int((signs == maj).sum())
        st['n_models'] = int(md.size)
        st['model_majority'] = 'right/up' if maj > 0 else 'left/down'
    if n == 0:
        st['dsi_mean'] = None
        st['moran_i'] = None
        st['frac_abs_gt_0_5'] = None
        return st
    dv = d[ok]
    rp, lp = int((dv > 0).sum()), int((dv < 0).sum())
    maj_cols = max(rp, lp)
    I, p_moran = moran_i(d)
    rho_v, p_v = spearman(d, V.astype(float))
    rho_u, p_u = spearman(d, U.astype(float))
    okr, okl = np.isfinite(agg['lat_pos']), np.isfinite(agg['lat_neg'])
    slope_p = (float(np.polyfit(V[okr].astype(float), agg['lat_pos'][okr], 1)[0])
               if okr.sum() > 3 else float('nan'))
    slope_n = (float(np.polyfit(V[okl].astype(float), agg['lat_neg'][okl], 1)[0])
               if okl.sum() > 3 else float('nan'))
    st.update(dict(
        dsi_mean=float(dv.mean()), dsi_median=float(np.median(dv)),
        dsi_sd_across_columns=float(dv.std(ddof=1)) if n > 1 else 0.0,
        dsi_q05=float(np.percentile(dv, 5)), dsi_q25=float(np.percentile(dv, 25)),
        dsi_q75=float(np.percentile(dv, 75)), dsi_q95=float(np.percentile(dv, 95)),
        frac_abs_gt_0_5=float(np.mean(np.abs(dv) > 0.5)),
        frac_abs_gt_0_8=float(np.mean(np.abs(dv) > 0.8)),
        n_cols_prefer_pos=rp, n_cols_prefer_neg=lp,
        frac_cols_majority_sign=float(maj_cols / n),
        cols_majority='pos' if rp >= lp else 'neg',
        binom_p_cols_vs_0_5=binom_p(maj_cols, n),
        model_sd_mean=float(np.nanmean(agg['dsi_sd'])),
        latency_slope_along_axis_pos=slope_p,
        latency_slope_along_axis_neg=slope_n,
        latency_q50_ms_pos=float(100 * DT * np.nanmedian(agg['lat_pos'])),
        moran_i=I, moran_p=p_moran,
        spearman_dsi_v=rho_v, spearman_dsi_v_p=p_v,
        spearman_dsi_u=rho_u, spearman_dsi_u_p=p_u,
    ))
    inner = ok & INTERIOR
    edge = ok & ~INTERIOR
    for name, m in (('interior', inner), ('edge', edge)):
        st['n_%s' % name] = int(m.sum())
        if m.sum():
            st['dsi_mean_%s' % name] = float(d[m].mean())
            st['frac_abs_gt_0_5_%s' % name] = float(np.mean(np.abs(d[m]) > 0.5))
        else:
            st['dsi_mean_%s' % name] = None
            st['frac_abs_gt_0_5_%s' % name] = None
    return st


def flag_low_amplitude(stats_by_type):
    pk = [stats_by_type[t]['peak_p50'] for t in TYPES if t in stats_by_type]
    mx = max(pk) if pk else float('nan')
    for st in stats_by_type.values():
        p = st.get('peak_p50', float('nan'))
        st['low_amplitude'] = bool(np.isfinite(mx) and np.isfinite(p)
                                   and mx > 0 and p < LOW_AMP_FRAC * mx)


# ---------------------------------------------------------------- 作图
def _num(x, fmt='%.2f', none='n/a'):
    """统计值可能是 None（全静默的类型），格式化时不能炸。"""
    if x is None:
        return none
    try:
        if not np.isfinite(float(x)):
            return none
    except Exception:
        return none
    return fmt % x


def _pct(x):
    return _num(None if x is None else 100 * x, '%.0f%%')


def make_figure(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from flyvis.analysis.visualization.plots import hex_scatter

    arms = result['arms']
    meta = result['stim_meta'][PRIMARY_AXIS]
    pal = ('#1f77b4', '#d62728', '#2ca02c', '#9467bd')
    fig = plt.figure(figsize=(20, 13), dpi=150)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 0.8, 0.85],
                          hspace=0.42, wspace=0.3)

    for k, t in enumerate(TYPES):
        agg = AGGS['trained'][t][PRIMARY_AXIS]
        st = arms['trained'][t]['stats']
        ax = fig.add_subplot(gs[0, k])
        vals = np.where(agg['silent'], np.nan, agg['dsi'])
        hex_scatter(U, V, vals, fill=True, max_extent=EXT, ax=ax, fig=fig,
                    cmap=plt.get_cmap('RdBu_r'), vmin=-1.0, vmax=1.0,
                    midpoint=0.0, cbar=False, frame=False, fontsize=9,
                    title='%s  per-column DSI  mean %s  (valid %d/%d)' % (
                        t, '%+.2f' % st['dsi_mean'] if st['dsi_mean'] is not None
                        else 'n/a', st['n_valid'], st['n_columns']))
        ax.set_aspect('equal'); ax.axis('off')

        ax = fig.add_subplot(gs[1, k])
        dv = vals[np.isfinite(vals)]
        ax.hist(dv, bins=np.linspace(-1, 1, 41), color='#2b6cb3', alpha=0.85)
        ax.axvline(0, color='k', lw=0.8)
        if st['dsi_mean'] is not None:
            ax.axvline(st['dsi_mean'], color='#c0392b', lw=1.4, ls='--')
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel('per-column DSI  (+ = prefers rightward)', fontsize=8)
        ax.set_ylabel('n columns', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title('dist: sd %s | >0.5 all %s / inner %s | models %s/%s' % (
            _num(st.get('dsi_sd_across_columns')),
            _pct(st.get('frac_abs_gt_0_5')),
            _pct(st.get('frac_abs_gt_0_5_interior')),
            st.get('n_models_majority_sign', '?'), st.get('n_models', '?')), fontsize=8)

    # 潜伏期-位置（retinotopy 自检）
    ax = fig.add_subplot(gs[2, 0])
    for t, c in zip(TYPES, pal):
        agg = AGGS['trained'][t][PRIMARY_AXIS]
        m = np.isfinite(agg['lat_pos'])
        ax.plot(V[m], (agg['lat_pos'][m] - meta['f_on']) * DT * 1000, '.',
                ms=2, color=c, alpha=0.5, label=t)
    ax.set_xlabel('column v index (rightward sweep hits low v first)', fontsize=8)
    ax.set_ylabel('peak latency (ms after bar onset)', fontsize=8)
    ax.set_title('retinotopy check: latency tracks column position', fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=6, markerscale=4)

    # 类型均值：水平轴 / 竖直轴 / 对照 / 随机权重
    ax = fig.add_subplot(gs[2, 1])
    labels, means, sds, cols = [], [], [], []
    for t in TYPES:
        s = arms['trained'][t]['stats']
        labels.append(t + '\nH'); means.append(s['model_mean_dsi_mean'])
        sds.append(s['model_mean_dsi_sd']); cols.append('#2b6cb3')
    for t in TYPES:
        s = arms['trained'][t].get('axis_vertical', {}).get('stats')
        if not s:
            continue
        labels.append(t + '\nV'); means.append(s['model_mean_dsi_mean'])
        sds.append(s['model_mean_dsi_sd']); cols.append('#63b3ed')
    if RUN_RANDOM and 'random' in arms:
        for t in TYPES:
            s = arms['random'][t]['stats']
            if s.get('model_mean_dsi_mean') is None:
                continue
            labels.append(t + '\nR'); means.append(s['model_mean_dsi_mean'])
            sds.append(s['model_mean_dsi_sd']); cols.append('#8c8c8c')
    for t in CONTROLS:
        if t in arms['trained']:
            s = arms['trained'][t]['stats']
            labels.append(t + '\nctrl'); means.append(s['model_mean_dsi_mean'])
            sds.append(s['model_mean_dsi_sd']); cols.append('#e0a800')
    xp = np.arange(len(labels))
    ax.bar(xp, means, yerr=sds, color=cols, capsize=2)
    ax.set_xticks(xp); ax.set_xticklabels(labels, fontsize=5.5, rotation=90)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_ylabel('mean per-model DSI', fontsize=8)
    ax.set_title('H = horizontal axis, V = vertical axis, R = random weights', fontsize=8)
    ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[2, 2])
    for t, c in zip(TYPES, pal):
        d = np.abs(AGGS['trained'][t][PRIMARY_AXIS]['dsi'])
        d = d[np.isfinite(d)]
        if d.size == 0:
            continue
        xs = np.sort(d)
        ax.plot(xs, np.arange(1, d.size + 1) / d.size, color=c, label=t)
    ax.set_xlabel('|DSI| per column', fontsize=8)
    ax.set_ylabel('cumulative fraction of columns', fontsize=8)
    ax.set_title('|DSI| cumulative distribution (horizontal)', fontsize=8)
    ax.tick_params(labelsize=7); ax.legend(fontsize=6)

    ax = fig.add_subplot(gs[2, 3]); ax.axis('off')
    lines = ['protocol',
             'tall bar %dx%d half-omm = %.1f x %.0f deg, %.0f deg/s, dt=1/200' % (
                 STIM['width'], STIM['height'], meta['bar_width_deg'],
                 meta['bar_length_deg'], meta['bar_speed_deg_s']),
             'readout = max-abs signed dev in bar-on window - pre-stim base',
             'DSI = (R_pos - R_neg)/(|R_pos|+|R_neg|+1e-9)',
             '',
             '%-6s %6s %6s %6s %6s' % ('type', 'DSI', 'sd', 'i/id', '>0.5')]
    for t in list(TYPES) + [c for c in CONTROLS if c in arms['trained']]:
        s = arms['trained'][t]['stats']
        lines.append('%-6s %6s %6s %6s %6s' % (
            t + ('*' if s.get('low_amplitude') else ''),
            _num(s.get('model_mean_dsi_mean'), '%+.2f'),
            _num(s.get('model_mean_dsi_sd'), '%.2f'),
            '%d/%d' % (s.get('n_models_majority_sign', 0), s.get('n_models', 0)),
            _pct(s.get('frac_abs_gt_0_5'))))
    if RUN_RANDOM and 'random' in arms:
        lines += ['', 'random weights (seed %d):' % SEED_RANDOM]
        for t in TYPES:
            s = arms['random'][t]['stats']
            lines.append('%-6s %6s %6s %6s %6s' % (
                t, _num(s.get('model_mean_dsi_mean'), '%+.2f'),
                _num(s.get('model_mean_dsi_sd'), '%.2f'),
                '%d/%d' % (s.get('n_models_majority_sign', 0), s.get('n_models', 0)),
                _pct(s.get('frac_abs_gt_0_5'))))
    lines += ['', 'i/id = models sharing the majority sign',
              '* peak < %.0f%% of strongest T4 -> DSI unresolved' % (100 * LOW_AMP_FRAC)]
    ax.text(0, 1, '\n'.join(lines), va='top', family='monospace', fontsize=7.2)

    fig.suptitle('t5  space-resolved direction selectivity  |  %s  |  K=%d  |  '
                 '721 hex columns x T4 subtypes' % (ENS, K_MODELS), fontsize=12)
    fig.savefig(OUT_PNG, bbox_inches='tight')
    plt.close(fig)


# ------------------------------------------------------------------ main
def load_old_fri():
    """旧口径（全屏闪光 per-type FRI）的上下文数值，用于对照说明。"""
    try:
        d = json.load(io.open('results/flyvis_retino.json', encoding='utf-8'))
        rows = d['arms']['trained_real']['rows']
        fr = {}
        for t in TYPES + CONTROLS:
            v = [r['fri'][t] for r in rows if r.get('fri') and t in r['fri']]
            v = [x for x in v if x is not None]
            if v:
                fr[t] = dict(mean=round(float(np.mean(v)), 4),
                             sd=round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0,
                             n=len(v))
        return {'source': 'results/flyvis_retino.json arms.trained_real.rows[].fri',
                'note': 'FRI = full-screen flash response index; a different quantity '
                        'from the moving-bar DSI, listed only for continuity',
                'fri': fr}
    except Exception as e:
        return {'error': repr(e)}


def main():
    print('=' * 78)
    print('t5 space-resolved DSI | %s | K=%d | dt=1/200 | bar %.0f deg/s' %
          (ENS, K_MODELS, STIM['speed'] * STIM['omm_width_deg']))
    print('=' * 78)

    stim, metas = {}, {}
    for axis in AXES:
        movies, meta = build_axis(axis)
        stim[axis], metas[axis] = movies, meta
        print('%s: %d frames, bar on [%d, %d), t_stim %.3f s | coverage %s | '
              'centroid drift %s' % (
                  axis, meta['n_frames'], meta['f_on'], meta['f_off'],
                  meta['t_stim_s'], meta['columns_covered'],
                  {k: round(v, 2) for k, v in meta['centroid_drift'].items()}))
        assert meta['columns_covered']['pos'] == N_HEX, 'bar misses columns'
        assert meta['columns_covered']['neg'] == N_HEX
        assert meta['pre_window_max_abs_diff'] == 0.0, 'pre-stim window differs'
        assert meta['centroid_drift']['pos'] * meta['centroid_drift']['neg'] < 0, \
            'pos/neg do not move in opposite directions'
    assert metas['horizontal']['centroid_drift']['pos'] > 0, 'pos is not rightward'
    assert metas['vertical']['centroid_drift']['pos'] > 0, 'pos is not +u'

    net = Network(**flyvis.NetworkDir(NET_DIR).config.network.to_dict())
    df = net.connectome.nodes.to_df()
    types = df['type'].values
    uu, vv = df['u'].values, df['v'].values

    colmap = {}
    for t in list(TYPES) + list(CONTROLS):
        if not (types == t).any():
            print('  [skip] %s not in connectome' % t)
            continue
        nodes = np.where(types == t)[0]
        hex_idx = np.array([HEX_POS[(int(a), int(b))]
                            for a, b in zip(uu[nodes], vv[nodes])])
        colmap[t] = (nodes, hex_idx)
        print('  %-4s nodes %4d -> %3d columns' % (t, len(nodes),
                                                   len(set(hex_idx.tolist()))))
        if t in TYPES:
            assert len(nodes) == N_HEX and len(set(hex_idx.tolist())) == N_HEX, \
                '%s is not exactly one node per hex column' % t

    ens = EnsembleView(ENS)
    result = {
        'protocol': {
            'stimulus': {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in STIM.items()},
            'axes': AXES, 'primary_axis': PRIMARY_AXIS, 'dt_s': DT,
            'readout': READOUT, 'dsi_formula': DSI_FORMULA,
            'silent_rule': 'max(|R_pos|,|R_neg|) < max(%g, %g x blank noise p95), '
                           'floor taken as the max over models' % (SILENT_ABS, NOISE_K),
            'low_amplitude_rule': 'peak_p50 < %g x strongest T4 subtype peak_p50'
                                  % LOW_AMP_FRAC,
            'n_permutations': N_PERM, 'ensemble': ENS, 'net_dir': NET_DIR,
            'k_models': K_MODELS, 'random_weights_seed': SEED_RANDOM,
            'run_random_arm': bool(RUN_RANDOM),
            'types': list(TYPES), 'controls': list(CONTROLS),
            'hex_extent': EXT, 'n_columns': N_HEX,
            'replaces': 'per-type mean FRI (full-screen flash) by a per-column '
                        'moving-bar DSI; no flash stimulus anywhere in this script',
        },
        'stim_meta': metas,
        'arms': {},
    }

    all_nodes = np.concatenate([colmap[t][0] for t in colmap])
    sl, off = {}, 0
    for t in colmap:
        sl[t] = slice(off, off + len(colmap[t][0]))
        off += len(colmap[t][0])

    def run_arm(tag, load_weights, n_models):
        per_model = {t: [] for t in colmap}
        qc_drift = []
        qc_fast = []
        for i in range(n_models):
            net.load_state_dict(load_weights(i), strict=True)
            row = {t: {} for t in colmap}
            blank = None
            for axis in AXES:
                devs = deviations(net, stim[axis], metas[axis], all_nodes, blank=blank)
                first_axis = blank is None
                blank = devs['blank']
                if first_axis:      # blank 只算一次，两条轴共用
                    qc_drift.append(devs['blank_dev_p95'])
                    qc_fast.append(devs['blank_hp_p95'])
                for t in colmap:
                    sub = {k: v[:, sl[t]] for k, v in devs.items()
                           if isinstance(v, np.ndarray)}
                    row[t][axis] = per_type_columns(sub, colmap[t][1], metas[axis])
                del devs
            for t in colmap:
                per_model[t].append(row[t])
            print('    %s model %d/%d (%.0f s)' % (tag, i + 1, n_models,
                                                   time.time() - t_start))
        AGGS[tag] = {}
        for t in colmap:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                noise = np.nanmax(np.stack([m['horizontal']['noise']
                                           for m in per_model[t]], 0), 0)
            nz = noise[np.isfinite(noise)]
            floor = max(SILENT_ABS, NOISE_K * np.percentile(nz, 95)) if nz.size else SILENT_ABS
            entry = {}
            AGGS[tag][t] = {}
            for axis in AXES:
                agg = aggregate([m[axis] for m in per_model[t]], 'max_abs_signed', floor)
                AGGS[tag][t][axis] = agg
                model_dsi = [float(np.nanmean(m[axis]['max_abs_signed']['dsi']))
                             for m in per_model[t]]
                stats = type_stats(agg, noise, model_dsi)
                sens = {}
                for mode in ('peak_rectified', 'window_mean'):
                    a2 = aggregate([m[axis] for m in per_model[t]], mode, floor,
                                   mask=agg['silent'])
                    d2 = a2['dsi'][np.isfinite(a2['dsi'])]
                    sens[mode] = dict(
                        dsi_mean=round(float(d2.mean()), 4) if d2.size else None,
                        frac_abs_gt_0_5=round(float(np.mean(np.abs(d2) > 0.5)), 4)
                        if d2.size else None)
                block = {'stats': stats, 'sensitivity_readouts': sens,
                         'dsi_per_column': [None if not np.isfinite(x)
                                            else round(float(x), 4) for x in agg['dsi']],
                         'dsi_sd_model': [None if not np.isfinite(x)
                                          else round(float(x), 4) for x in agg['dsi_sd']],
                         'frac_models_right_per_column':
                             [None if not np.isfinite(x) else round(float(x), 3)
                              for x in agg['frac_models_right']]}
                if n_models >= 2:
                    h = n_models // 2
                    a1 = aggregate([m[axis] for m in per_model[t][:h]],
                                   'max_abs_signed', floor)
                    a2 = aggregate([m[axis] for m in per_model[t][h:]],
                                   'max_abs_signed', floor)
                    rho, _ = spearman(a1['dsi'], a2['dsi'])
                    block['split_half'] = dict(
                        spearman=round(float(rho), 4) if np.isfinite(rho) else None,
                        n_first=h, n_second=n_models - h)
                if axis == PRIMARY_AXIS:
                    entry['stats'] = stats
                    entry['sensitivity_readouts'] = sens
                    entry['dsi_per_column'] = block['dsi_per_column']
                    entry['dsi_sd_model'] = block['dsi_sd_model']
                    entry['frac_models_right_per_column'] = \
                        block['frac_models_right_per_column']
                    entry['split_half'] = block.get('split_half')
                else:
                    entry['axis_%s' % axis] = block
            result['arms'].setdefault(tag, {})[t] = entry
        flag_low_amplitude({t: result['arms'][tag][t]['stats'] for t in colmap})
        result['qc_' + tag] = ({
            'blank_dev_p95_per_model': [round(float(x), 4) for x in qc_drift],
            'blank_highpass_p95_per_model': [round(float(x), 4) for x in qc_fast],
            'note': 'blank run = constant 0.5 grey, same frame count, same window. '
                    'blank_dev_p95 includes slow drift (this is what made t_pre=1.0 s '
                    'necessary); blank_highpass_p95 keeps only >~9.5 Hz and is the '
                    'noise scale used for the silent rule'} if qc_drift else {})

    print('[trained arm] %d pretrained models' % K_MODELS)

    def trained_ck(i):
        return torch.load(ens[i].get_checkpoint('best'), map_location='cpu',
                          weights_only=False)['network']

    run_arm('trained', trained_ck, K_MODELS)

    if RUN_RANDOM:
        print('[random-weights arm] seed %d, 1 model' % SEED_RANDOM)

        def rand_ck(i):
            g = torch.Generator().manual_seed(SEED_RANDOM + i)
            sd = net.state_dict()
            with torch.no_grad():
                for k, p in sd.items():
                    if p.numel() > 1 and p.is_floating_point():
                        m, s = float(p.mean()), float(p.std())
                        sd[k] = torch.normal(m, max(s, 1e-3), size=p.shape,
                                             generator=g).to(p.dtype)
            return sd

        run_arm('random', rand_ck, 1)

    n_rows = 0
    with io.open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        f.write('arm,type,axis,u,v,dsi,dsi_sd_model,frac_models_right,'
                'r_pos,r_neg,silent\n')
        for tag in ('trained', 'random'):
            if tag not in AGGS:
                continue
            for t in colmap:
                a = AGGS[tag][t][PRIMARY_AXIS]
                fr = a['frac_models_right']
                for i in range(N_HEX):
                    f.write('%s,%s,%s,%d,%d,%.6f,%.6f,%s,%.6f,%.6f,%d\n' % (
                        tag, t, PRIMARY_AXIS, U[i], V[i], a['dsi'][i], a['dsi_sd'][i],
                        '' if not np.isfinite(fr[i]) else '%.3f' % fr[i],
                        a['r_pos'][i], a['r_neg'][i], int(a['silent'][i])))
                    n_rows += 1
    print('wrote %s (%d rows)' % (OUT_CSV, n_rows))

    result['elapsed_s'] = round(time.time() - t_start, 1)
    result['n_csv_rows'] = n_rows
    result['context_old_flash_fri'] = load_old_fri()
    with io.open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print('wrote %s' % OUT_JSON)

    make_figure(result)
    print('wrote %s' % OUT_PNG)

    print('\n' + '=' * 78)
    print('%-6s %7s %7s %8s %7s %8s %8s %9s' %
          ('type', 'DSI_H', 'sd_K', 'models', 'cols>.5', 'split1/2', 'MoranI', 'DSI_V'))
    for t in list(TYPES) + [c for c in CONTROLS if c in result['arms']['trained']]:
        e = result['arms']['trained'][t]
        s = e['stats']
        si = (e.get('split_half') or {}).get('spearman', 'n/a')
        v = e.get('axis_vertical', {}).get('stats', {}).get('model_mean_dsi_mean')
        print('%-6s %+7.3f %7.3f %8s %7s %8s %8s %9s%s' % (
            t, s.get('model_mean_dsi_mean', float('nan')),
            s.get('model_mean_dsi_sd', float('nan')),
            '%d/%d' % (s.get('n_models_majority_sign', 0), s.get('n_models', 0)),
            _pct(s.get('frac_abs_gt_0_5')),
            si, '%.3f' % s['moran_i'] if 'moran_i' in s else '-',
            '%+.3f' % v if v is not None else 'n/a',
            ' *lowamp' if s.get('low_amplitude') else ''))
    if RUN_RANDOM and 'random' in result['arms']:
        print('random weights (negative control):')
        for t in TYPES:
            s = result['arms']['random'][t]['stats']
            print('  %-6s %s | peak_p50 %.4f | floor %.4f' % (
                t, '%+.3f' % s['model_mean_dsi_mean']
                if s.get('model_mean_dsi_mean') is not None else 'n/a',
                s['peak_p50'], s['noise_floor']))
    print('\nsensitivity readouts (horizontal axis, mean DSI):')
    for t in TYPES + tuple(c for c in CONTROLS if c in result['arms']['trained']):
        r = result['arms']['trained'][t]
        print('  %-4s max_abs %s | peak_rect %s | mean %s' % (
            t,
            '%+.3f' % r['stats']['model_mean_dsi_mean']
            if r['stats'].get('model_mean_dsi_mean') is not None else 'n/a',
            '%+.3f' % r['sensitivity_readouts']['peak_rectified']['dsi_mean']
            if r['sensitivity_readouts']['peak_rectified']['dsi_mean'] is not None else 'n/a',
            '%+.3f' % r['sensitivity_readouts']['window_mean']['dsi_mean']
            if r['sensitivity_readouts']['window_mean']['dsi_mean'] is not None else 'n/a'))
    print('total %.0f s' % result['elapsed_s'])
    print('FLYVIS_T5_SPACE_DSI_OK')


if __name__ == '__main__':
    main()
