"""校验 RESULTS_SUMMARY.md 里的每个 headline 数字，是否与 results/*.json 一致。

原则：文档里的数不许手抄，必须能追溯到某个 JSON 的某个字段。
每个断言 = (说明, 期望值, 容差, 取数函数)。
"""
import io
import json
import os
import sys

import numpy as np

R = 'results'
FAIL = []
PASS = []


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    with io.open(p, encoding='utf-8') as f:
        return json.load(f)


def check(label, expected, actual, tol=5e-4):
    ok = actual is not None and abs(float(actual) - float(expected)) <= tol
    (PASS if ok else FAIL).append((label, expected, actual, ok))
    print('%s  %-52s expected %-12s got %s'
          % ('PASS' if ok else 'FAIL', label, expected,
             'MISSING' if actual is None else float('%.6g' % float(actual))))


def check_rel(label, expected, actual, rel=0.05):
    """p 值这类量级跨十进制的，用相对容差。"""
    ok = actual is not None and abs(float(actual) - float(expected)) <= rel * abs(float(expected))
    (PASS if ok else FAIL).append((label, expected, actual, ok))
    print('%s  %-52s expected %-12s got %s'
          % ('PASS' if ok else 'FAIL', label, expected,
             'MISSING' if actual is None else float('%.6g' % float(actual))))


# ---------- 1. P1 n=50 ----------
d = load('_captain_k50_120hex.json')
e = d['effect']
check('P1 real mean|DSI| (n=50)', 0.47051, e['real_mean'])
check('P1 r2   mean|DSI| (n=50)', 0.43306, e['r2_mean'])
check('P1 paired diff', -0.03745, e['diff_mean'])
check('P1 relative %', -7.96, e['relative_pct'], 0.02)
check('P1 t(49)', -6.514, e['t'])
check_rel('P1 p', 3.75e-08, e['p'])
check('P1 negative count', 43, e['n_negative'], 0)
check('P1 cohen dz', -0.921, e['cohens_dz'])

# ---------- 2. P2 n=50 ----------
d = load('flyvis_r2_dsi_p2_n50_verifier.json')
s = d['summary']
check('P2 real mean|DSI| (n=50)', 0.28315, s['real_mean'], 1e-4)
check('P2 r2 mean|DSI| (n=50)', 0.22404, s['r2_mean'], 1e-4)
check('P2 paired diff', -0.05911, s['diff_mean'], 1e-4)
check('P2 relative %', -20.88, s['relative_pct'], 0.02)
check('P2 t(49)', -5.182, s['t'], 1e-3)
check_rel('P2 p', 4.13e-06, s['p'])
check('P2 negative count', 39, s['n_negative'], 0)
check('P2 dz', -0.733, s['dz'], 1e-3)
check('P2 CI low', -0.08203, s['ci95_diff'][0], 1e-4)

# ---------- 3. P2 子集 ----------
d = load('flyvis_r2_dsi_multiseed.json')
eff = d['effect']['paired_diff_mean_abs_dsi']
check('P2 model0-4 diff', -0.1185, eff['mean'])
check('P2 model0-4 t(9)', -12.66, eff['t'], 0.02)
check('P2 model0-4 seeds negative', 10, eff['n_seeds_negative'], 0)
check_rel('P2 model0-4 p', 4.87e-07, eff['p'])

d = load('flyvis_r2_dsi_models5to9.json')
eff = d['effect']['paired_diff_mean_abs_dsi']
check('P2 model5-9 diff (10 seeds)', -0.0933, eff['mean'])
check('P2 model5-9 t(9)', -9.50, eff['t'], 0.02)
check('P2 model5-9 relative %', -27.7, eff['relative_pct'], 0.1)

# ---------- 4. flash ----------
d = load('flyvis_four_arms.json')
check('flash trained bal (5 models)', 0.7532, d['balanced']['trained']['mean'])
check('flash random bal', 0.561, d['balanced']['random']['mean'], 1e-3)
check('flash weight-shuffle bal', 0.542, d['balanced']['shuffled']['mean'], 1e-3)

d = load('flyvis_retino_multiseed.json')
check('flash r2+trained bal (10 seeds)', 0.74651, d['across_seeds']['retino_balanced_mean'], 1e-4)
check('flash paired diff r2-real', -0.00667, d['across_seeds']['paired_diff_mean'], 1e-4)
check('flash seeds with positive effect', 3, d['across_seeds']['n_seeds_with_positive_effect'], 0)

d = load('flyvis_r2_random_verifier.json')
check('flash r2+random bal', 0.5762, d['mean'], 1e-3)

# ---------- 5. amplitude ----------
d = load('flyvis_amplitude_control.json')
el = d['elasticity']
meas = el['measured_dsi_change_at_minus_0p5663pct']
check('amplitude a=0.9943 model0 %', -0.677, meas[0], 1e-3)
check('amplitude a=0.9943 model1 %', -2.391, meas[1], 1e-3)
check('amplitude a=0.9943 model2 %', -0.551, meas[2], 1e-3)
con = d['conclusion']
check('amplitude-matched gap model0 %', -11.901, con['r2_gap_after_global_amplitude_match_pct'][0], 1e-3)
check('amplitude-matched gap mean %', -10.816, con['r2_gap_after_global_amplitude_match_mean_pct'], 1e-3)
check('observed gap mean %', -10.83, con['observed_r2_dsi_gap_mean_pct'], 1e-2)

# ---------- 6. spec audit ----------
d = load('flyvis_r2_spec_audit.json')
check('spec audit: valid seeds', 10, d['n_valid'], 0)
check('spec audit: invalid seeds', 0, d['n_invalid'], 0)
row0 = d['rows'][0]
check('spec audit: rows equal', 1513231, row0['rows_spec'], 0)
check('spec audit: no new cell pairs', 0, row0['only_new'], 0)
pct = 100.0 * row0['n_syn_changed_pairs'] / row0['cell_pairs_common']
ok_pct = 61.7 <= pct <= 64.0
(PASS if ok_pct else FAIL).append(('spec audit: changed pairs pct in 61.7-64.0', None, pct, ok_pct))
print('%s  %-52s range %-12s got %s' % ('PASS' if ok_pct else 'FAIL',
      'spec audit: changed cell pairs %', '61.7-64.0', round(pct, 2)))

# ---------- 7. t13 localization ----------
d = load('flyvis_t13_localize.json')
rows = {r['arm']: r for r in d['rows']}
check('t13 real T4a', 0.7269, rows['real']['T4a'])
check('t13 gain_T4 T4a', 0.6595, rows['gain_T4']['T4a'])
check('t13 gain_T4 T4a drop %', -9.27, rows['gain_T4']['T4a_drop_pct'], 1e-2)
check('t13 gain_L T4a drop %', -0.04, rows['gain_L']['T4a_drop_pct'], 1e-2)
check('t13 gain_T5 T4a drop %', 0.30, rows['gain_T5']['T4a_drop_pct'], 1e-2)
check('t13 gain_all T4a drop %', -7.97, rows['gain_all']['T4a_drop_pct'], 1e-2)
check('t13 gain_R shuffled edges', 0, rows['gain_R']['truly_moved'], 0)

# ---------- 8. t12 from-scratch pilot ----------
d = load('flyvis_t12_fromscratch_pilot.json')
for r in d['rows']:
    check('t12 pilot %s final acc' % r['tag'], 0.500, r['final_acc'], 1e-9)

# ---------- 9. t11 retrain ----------
d = load('flyvis_retrain_two_arms.json')
check('t11 real final acc', 0.9688, d['arms']['real']['final_acc'], 1e-4)
check('t11 r2 final acc', 0.7500, d['arms']['r2']['final_acc'], 1e-4)
check('t11 delta', -0.21875, d['arms']['r2']['final_acc'] - d['arms']['real']['final_acc'], 1e-4)
if 'structure_seed_replication' in d:
    rep = d['structure_seed_replication']
    print('   [multiseed] keys:', list(rep.keys())[:6])

# ---------- 10. t14 / t14c 线索混杂检验 ----------
d14 = load('flyvis_t14_probe.json')
if d14:
    m = {r['arm']: r['cv_mean'] for r in d14['rows']}
    check('t14 random_real CV', 0.9167, m['random_real'], 1e-3)
    check('t14 random_s0 CV', 0.9667, m['random_s0'], 1e-3)
    check('t14 trained CV', 1.0000, m['trained'], 1e-3)

d14c = load('flyvis_t14c_control.json')
if d14c:
    m = {r['arm']: r for r in d14c['rows']}
    check('t14c random_real B (frames shuffled)', 0.950, m['random_real']['B_shuffled'], 1e-3)
    check('t14c random_real C (mirrored)', 0.717, m['random_real']['C_mirrored'], 1e-3)
    check('t14c random_s0  C (mirrored)', 0.833, m['random_s0']['C_mirrored'], 1e-3)
    check('t14c trained    B (frames shuffled)', 0.600, m['trained']['B_shuffled'], 1e-3)
    check('t14c trained    C (mirrored)', 1.000, m['trained']['C_mirrored'], 1e-3)
    for arm in m:
        ok = 0.35 <= m[arm]['D_label_permuted'] <= 0.65
        (PASS if ok else FAIL).append(('t14c %s label-permutation ~chance' % arm, None, m[arm]['D_label_permuted'], ok))
        print('%s  %-52s range %-12s got %s' % ('PASS' if ok else 'FAIL',
              't14c %s label-permutation' % arm, '0.35-0.65', m[arm]['D_label_permuted']))

# ---------- 11. t15 NS-probe ----------
d15 = load('flyvis_t15_nsprobe.json')
if d15:
    ns = d15['ns_probe']
    bm = d15['baseline_mean_feature']
    br = d15['baseline_random_direction']
    check('t15 NS-probe d_struct', 0.0, ns['d_struct']['mean'], 999)  # 只打印，判定在下面
    ok = abs(ns['d_struct']['mean']) > abs(br['d_struct']['mean']) * 2
    (PASS if ok else FAIL).append(('t15 d_struct > 2x random', None, ns['d_struct']['mean'], ok))
    print('%s  %-52s %-12s got %.3f (random %.3f)'
          % ('PASS' if ok else 'FAIL', 't15 d_struct beats random direction',
             '>2x', ns['d_struct']['mean'], br['d_struct']['mean']))
    ok2 = abs(ns['d_amp']['mean']) < abs(ns['d_struct']['mean'])
    (PASS if ok2 else FAIL).append(('t15 amp leakage < structural', None, ns['d_amp']['mean'], ok2))
    print('%s  %-52s %-12s got %.3f (struct %.3f)'
          % ('PASS' if ok2 else 'FAIL', 't15 amp leakage smaller than struct',
             '<', ns['d_amp']['mean'], ns['d_struct']['mean']))
    print('   [t15] baseline mean-feature d_struct %.3f' % bm['d_struct']['mean'])

# ---------- 12. t15b NS-probe 交叉验证 ----------
d15b = load('flyvis_t15b_crossvalidate.json')
if d15b:
    c = d15b['cases']
    rnd = c.get('random_direction_cross_both', {}).get('d_struct', {}).get('mean', 0.0)
    for name in ('same_shuffle_same_stim', 'cross_shuffle', 'cross_stim', 'cross_both'):
        v = c[name]['d_struct']['mean']
        print('   [t15b] %-22s d_struct %+.3f  d_amp %+.3f  d_pos %+.3f'
              % (name, v, c[name]['d_amp']['mean'], c[name]['d_pos']['mean']))
    cb = c['cross_both']
    ok = cb['d_struct']['mean'] >= 0.5 and cb['d_struct']['mean'] >= 2 * max(abs(rnd), 1e-6)
    (PASS if ok else FAIL).append(('t15b cross_both >= 0.5 and >=2x random', None,
                                   cb['d_struct']['mean'], ok))
    print('%s  %-52s %-12s got %.3f (random %.3f)'
          % ('PASS' if ok else 'FAIL', 't15b cross_both beats random',
             '>=0.5 & 2x', cb['d_struct']['mean'], rnd))
    ok2 = abs(cb['d_amp']['mean']) < abs(cb['d_struct']['mean']) and \
          abs(cb['d_pos']['mean']) < abs(cb['d_struct']['mean'])
    (PASS if ok2 else FAIL).append(('t15b cross_both nuisances smaller', None, None, ok2))
    print('%s  %-52s %-12s d_amp %+.3f d_pos %+.3f vs d_struct %.3f'
          % ('PASS' if ok2 else 'FAIL', 't15b cross_both nuisances smaller than struct',
             '<', cb['d_amp']['mean'], cb['d_pos']['mean'], cb['d_struct']['mean']))

# ---------- 13. t13 两结构种子 ----------
d13b = load('flyvis_t13_localize_2seeds.json')
if d13b:
    rows = {(r['shuffle_seed'], r['arm']): r for r in d13b['rows']}
    check('t13 seed0 gain_T4 drop %', -9.27, rows[(0, 'gain_T4')]['T4a_drop_pct'], 1e-2)
    check('t13 seed1 gain_T4 drop %', -4.31, rows[(1, 'gain_T4')]['T4a_drop_pct'], 1e-2)
    check('t13 seed0 gain_T5 drop %', 0.30, rows[(0, 'gain_T5')]['T4a_drop_pct'], 1e-2)
    check('t13 seed1 gain_T5 drop %', 0.12, rows[(1, 'gain_T5')]['T4a_drop_pct'], 1e-2)
    check('t13 seed1 gain_L drop %', -1.18, rows[(1, 'gain_L')]['T4a_drop_pct'], 1e-2)
    both_neg = all(rows[(s, 'gain_T4')]['T4a_drop_pct'] < -2 for s in (0, 1))
    (PASS if both_neg else FAIL).append(('t13 gain_T4 down in both seeds', None, None, both_neg))
    print('%s  %-52s %-12s seed0 %.2f%% seed1 %.2f%%'
          % ('PASS' if both_neg else 'FAIL', 't13 gain_T4 drops >2% in both seeds', 'both < -2',
             rows[(0, 'gain_T4')]['T4a_drop_pct'], rows[(1, 'gain_T4')]['T4a_drop_pct']))
    both_zero = all(abs(rows[(s, 'gain_T5')]['T4a_drop_pct']) < 1.0 for s in (0, 1))
    (PASS if both_zero else FAIL).append(('t13 gain_T5 ~0 in both seeds', None, None, both_zero))
    print('%s  %-52s %-12s seed0 %+.2f%% seed1 %+.2f%%'
          % ('PASS' if both_zero else 'FAIL', 't13 gain_T5 ~0 in both seeds', '|x|<1',
             rows[(0, 'gain_T5')]['T4a_drop_pct'], rows[(1, 'gain_T5')]['T4a_drop_pct']))

# ---------- 14. t15c NS-probe v2 ----------
d15c = load('flyvis_t15c_nsprobe_v2.json')
if d15c:
    c = d15c['cases']
    check('t15c same d_struct', 0.499, c['same']['d_struct'], 1e-3)
    check('t15c cross_shuffle d_struct', 0.271, c['cross_shuffle']['d_struct'], 1e-3)
    check('t15c cross_stim d_struct', 0.876, c['cross_stim']['d_struct'], 1e-3)
    check('t15c cross_both d_struct', 0.809, c['cross_both']['d_struct'], 1e-3)
    check('t15c cross_both d_amp', -0.021, c['cross_both']['d_amp'], 1e-3)
    check('t15c cross_both d_pos_mean', -0.026, c['cross_both']['d_pos_mean'], 1e-3)
    check('t15c random direction', 0.049, c['random_direction']['d_struct'], 1e-3)
    ok = c['cross_both']['d_struct'] >= 0.5 and \
        abs(c['cross_both']['d_pos_mean']) < 0.25 and \
        abs(c['cross_both']['d_amp']) < 0.2
    (PASS if ok else FAIL).append(('t15c meets pre-registered criteria', None, None, ok))
    print('%s  %-52s %-12s d_struct %.3f d_pos %.3f d_amp %.3f'
          % ('PASS' if ok else 'FAIL', 't15c meets pre-registered criteria',
             'd>=.5,p<.25,a<.2', c['cross_both']['d_struct'],
             c['cross_both']['d_pos_mean'], c['cross_both']['d_amp']))

# ---------- 15. t15d NS-probe v3 ----------
d15d = load('flyvis_t15d_nsprobe_v3.json')
if d15d:
    c = d15d['cases']
    check('t15d fit_s0_test_s2', 0.540, c['fit_s0_test_s2']['d_struct'], 1e-3)
    check('t15d fit_s0s1_test_s2', 0.663, c['fit_s0s1_test_s2']['d_struct'], 1e-3)
    check('t15d fit_s0s1_test_s2_B', 1.535, c['fit_s0s1_test_s2_B']['d_struct'], 1e-3)
    check('t15d random direction', 0.078, c['random_direction']['d_struct'], 1e-3)
    cb = c['fit_s0s1_test_s2_B']
    ok = (cb['d_struct'] >= 0.5 and cb['d_struct'] >= 2 * abs(c['random_direction']['d_struct'])
          and abs(cb['d_amp']) < 0.2 and abs(cb['d_pos_mean']) < 0.25)
    (PASS if ok else FAIL).append(('t15d meets all pre-registered criteria', None, None, ok))
    print('%s  %-52s %-12s d %.3f rand %.3f amp %.3f pos %.3f'
          % ('PASS' if ok else 'FAIL', 't15d meets all pre-registered criteria',
             'all 4', cb['d_struct'], c['random_direction']['d_struct'],
             cb['d_amp'], cb['d_pos_mean']))
    better = cb['d_struct'] > 0.271
    (PASS if better else FAIL).append(('t15d beats v2 cross_shuffle 0.271', None, None, better))
    print('%s  %-52s %-12s got %.3f' % ('PASS' if better else 'FAIL',
          't15d beats v2 cross_shuffle', '>0.271', cb['d_struct']))

# ---------- 16. t16 跨扰动类型 ----------
d16 = load('flyvis_t16_cross_perturbation.json')
if d16:
    c = d16['cases']
    check('t16 r2->r2', 0.499, c['fit_r2_test_r2']['d_struct'], 1e-3)
    check('t16 r2->gp', 0.566, c['fit_r2_test_gp']['d_struct'], 1e-3)
    check('t16 gp->gp', 1.037, c['fit_gp_test_gp']['d_struct'], 1e-3)
    check('t16 gp->r2', 0.191, c['fit_gp_test_r2']['d_struct'], 1e-3)
    check('t16 random', 0.057, c['random_direction']['d_struct'], 1e-3)
    fwd = c['fit_r2_test_gp']['d_struct'] >= 0.5
    rev = c['fit_gp_test_r2']['d_struct'] >= 0.5
    (PASS if (fwd and not rev) else FAIL).append(('t16 asymmetric transfer', None, None, fwd and not rev))
    print('%s  %-52s %-12s r2->gp %.3f (%s)  gp->r2 %.3f (%s)'
          % ('PASS' if (fwd and not rev) else 'FAIL',
             't16 asymmetric: r2->gp passes, gp->r2 does not', 'asym',
             c['fit_r2_test_gp']['d_struct'], 'pass' if fwd else 'fail',
             c['fit_gp_test_r2']['d_struct'], 'pass' if rev else 'fail'))

# ---------- 汇总 ----------
print('\n%d passed, %d failed' % (len(PASS), len(FAIL)))
if FAIL:
    print('\nFAILED:')
    for lab, exp, act, _ in FAIL:
        print('  - %-50s expected %s got %s' % (lab, exp, act))
    sys.exit(1)
print('SUMMARY_VERIFY_OK')
