# flyvis: structure vs training — and a readout that isn't fooled

Decomposing what the **connectome** contributes versus what **training** contributes in
[flyvis](https://github.com/TuragaLab/flyvis) (Lappalainen et al., *Nature* 634, 1132–1140, 2024),
plus a nuisance-orthogonal readout (**NS-probe**) that can actually see structural change.

Everything here is measured on CPU (Intel Ultra 7 155H, 22 threads, 31.5 GB) with the
**official 50 pretrained models**. Every number in the results doc is checked against the
underlying JSON by `scripts/verify_summary.py` — currently **92 checks, 0 failures**.

---

## TL;DR

| Question | Answer | Evidence |
|---|---|---|
| What produces the ON/OFF polarity readout? | **Training** | 0.753 (trained) vs 0.561 (random weights) balanced accuracy |
| Can a full-field flash readout see structure? | **No — provably blind** | uniform input only sees per-edge synapse sums; shuffling that preserves the sum moves it by 0.6% |
| Does structure matter for direction selectivity? | **Yes** | Δ = −0.0375 (n=50, p=3.8e−8) and −0.0591 (n=50, p=4.1e−6) on two independent readouts |
| How big is it? | **No single number** | Δ ≈ 0.061 − 0.425 × baseline \|DSI\|; protocol and baseline both change it |
| Is it an amplitude artefact? | **No** | matching global synapse count leaves the gap at −10.82% vs −10.83% |
| Where does it come from? | **Medulla→T4 input synapses** | shuffling only those 25 edges gives −9.3%/−4.3% (2 seeds); lamina and T5 shuffles give ~0 |
| Does structure help learning? | **It changes speed, not the ceiling** | retrain endpoint Δ = −0.010 (4 structure seeds, 96 eval movies); warm-up is 2–3.5× slower |

---

## The readout problem, and NS-probe

A full-field flash readout is **structurally blind by construction**: under uniform input every
target cell receives `Σ_slot n_syn × const`, so any perturbation that preserves the per-edge sum
is invisible. Measured: 0.753 → 0.747.

Spatial DSI does see the change (−8% to −21%), but it is a hand-picked readout and is sensitive to
amplitude and stimulus position.

**NS-probe** instead solves for the readout direction:

```
d      = E[ R(shuffled structure) − R(real structure) ]     # what we want to detect
a_k    = E[ R(nuisance k) − R(real structure) ]             # amplitude, position shifts...
w      ∝ (Σ_k a_k a_kᵀ + λI)⁻¹ d
```

i.e. project along the structural direction while cancelling the nuisance subspace.
The linear algebra is textbook (Fisher discriminant / orthogonal projection);
the contribution here is the **formulation, the acquisition protocol and the validation protocol**.

### Validated with held-out *structure* and held-out *stimuli*

5 models, 8 movies per half, leave-one-model-out, structure direction averaged over shuffles s0+s1,
tested on a **shuffle never used in fitting** (s2) and a **different stimulus set**:

| Case | d_struct | d_amp | d_pos |
|---|---|---|---|
| random direction | +0.078 | — | — |
| full-field mean feature (flash-style) | −0.187 | −0.023 | −0.386 |
| **NS-probe (s0+s1 → s2, new stimuli)** | **+1.535** | **−0.063** | **−0.082** |

Pre-registered criteria (written before the run): `d_struct ≥ 0.5`, `≥ 2×` random,
`|d_amp| < 0.2`, `|d_pos| < 0.25` — all four pass.

Version trade-off, measured:

| version | nuisance suppression | sensitivity to an unseen shuffle |
|---|---|---|
| v1 (single position direction) | poor (0.459) | good (0.582) |
| v2 (3-direction position subspace) | good (0.026) | poor (0.271) |
| **v3 (v2 + multi-shuffle average)** | good (0.063–0.082) | good (0.54–1.54) |

Full method + decision rules: [`results/nsprobe_spec.md`](results/nsprobe_spec.md).

---

## What this does NOT show

- **r2 only redistributes synapse counts within edges; it never touches type-level wiring.**
  So every structural effect here is a **lower bound**, not an upper bound.
- **Photoreceptor→lamina is not covered at all**: those 26 edges carry a single nonzero offset each,
  so the shuffle has nothing to permute there (the `gain_R` arm is a no-op, not a null result).
- All stimuli are synthetic moving bars / flashes, not natural optic flow.
- Cross-network generalisation is untested: `torch.manual_seed` does **not** change flyvis
  initialisation (all tensors hash-identical across seeds), so a "random network" is one
  deterministic network per connectome.
- 5 models, 8 movies per half — effect sizes and directions, not population confidence intervals.

---

## Reproduce

```bash
# environment
python -m venv .venv_flyvis
.venv_flyvis/Scripts/pip install flyvis==1.2.0 torch --index-url https://download.pytorch.org/whl/cpu

# official pretrained models (50), then:
export FLYVIS_ROOT_DIR=<your flyvis_data>
python scripts/flyvis_four_arms.py            # flash readout: trained / random / weight-shuffle
python scripts/flyvis_t5_space_dsi.py         # per-column DSI (P3 protocol)
python scripts/flyvis_t13_localize.py         # per-stage localisation (2 structure seeds)
python scripts/flyvis_t15d_nsprobe_v3.py      # NS-probe v3, cross-shuffle + cross-stimulus
python scripts/verify_summary.py              # re-check every headline number against results/*.json
```

`scripts/verify_summary.py` is the entry point if you only want to audit the claims:
it re-reads `results/*.json` and asserts each printed number in `RESULTS_SUMMARY.md`.

---

## Bugs found along the way (filed upstream)

| Repo | Issue | What it breaks |
|---|---|---|
| flyvis | [#34](https://github.com/TuragaLab/flyvis/issues/34) + [PR #35](https://github.com/TuragaLab/flyvis/pull/35) | `Ensemble.argsort()` raises on the official release (`epe.h5` absent, no fallback) |
| flyvis | [#36](https://github.com/TuragaLab/flyvis/issues/36) | `os.path.sep` in model names → `ens['flow/0000/000']` fails on Windows |
| flyvis | [#37](https://github.com/TuragaLab/flyvis/issues/37) | `command -v bsub` returns an error string on cmd → always picks LSF |
| datamate | [#25](https://github.com/flyvis/datamate/issues/25) | PyPI 1.0.0 still ships a `_write_h5` that crashes on Windows; the fix is on `main`, unreleased |
| datamate | [#26](https://github.com/flyvis/datamate/issues/26) | `d.extend()` always raises `WinError 32`; the lock retry is dead code on Windows |
| datamate | [#27](https://github.com/flyvis/datamate/issues/27) | keys differing only in case silently collide → data loss |

While building this I also had to fix a local `datamate/io.py` file-handle bug to get any training
running at all (see `FLYVIS_STATUS.md`).

---

## Layout

```
RESULTS_SUMMARY.md      all results, with n / protocol / limits for every number
FLYVIS_STATUS.md        chronological lab notes, including the retractions
results/nsprobe_spec.md method spec + pre-registered decision rules
results/*.json          raw per-model numbers behind every claim
scripts/                experiments + the verifier
```

## 中文摘要

用 flyvis 官方 50 个预训练模型，在 CPU 上把「连接组结构」和「训练」的贡献拆开：

- 训练决定有没有方向选择性（0.753 vs 0.561）
- 结构决定方向选择性有多好，且只集中在「髓质→T4」那 28 条输入边上
- 全屏闪光读不出结构，是**构造性盲区**，不是结构无用
- 提出并验证 **NS-probe**：把结构方向与幅度/位置等混杂方向分开，对未见过的打乱仍有 d=1.54 的效应量

所有数字都由 `scripts/verify_summary.py` 逐条对回原始 JSON（92 项全过）。限制写在
`RESULTS_SUMMARY.md` 的「不能说的话」一节。
