"""Study 2, after the result: a null built from the market by shifting the topology in time.

Declared here on 2026-12-02, before any of it is computed on market data.

Context. The primary test of the early-warning study (docs/early-warning-plan.md) compares the
market's S = 0.066 with 99 synthetic null markets (p = 0.08). Those null markets separate their
regimes more easily than the market does (the baselines' ROC-AUC is 0.56-0.83 on them and 0.29 on
the market; README, Section 6.4), so a null built from the market itself answers a question the
synthetic one cannot: is the market's gain from topology unusual for topological features that keep
the market's own distribution and autocorrelation but have no alignment with the labels?

Null. The block of topological features (the L1 and L2 norms of Gidea & Katz, one row per window)
is shifted circularly in time by k windows against everything else: the labels, the held-out blocks
and the baselines stay in place, and row i takes the topology of window i - k (mod n). The shift
keeps the marginal distribution and the autocorrelation of the topology and breaks only its
alignment with the labels and the baselines. For each shift the plan's statistic S is recomputed:
under leave one episode out, the mean over the nine held-out blocks of the class-balanced log-loss
of the forest on the baselines minus that of the forest on the shifted topology plus the baselines,
each averaged over the seeds.

Fixed here:
- 99 shifts, evenly spaced from 20 windows to n - 20 windows and rounded to whole windows (n = 1 748
  on the market): in both directions every shift exceeds a window (10 steps) plus the purge gap
  (9 windows).
- p = (1 + #{S_k >= S}) / 100, with S the market's unshifted value, which this run must reproduce
  exactly (results/early_warning/market.json, S = 0.0665).
- Windows, labels, features, held-out blocks, purge gap, forests (300 trees, min_samples_leaf=5,
  balanced class weights) and seeds 0-9 as in scripts/early_warning.py, on the frozen indices.
- Reading: if p <= 0.05, the gain from topology on market data is unusual for topology with the
  market's own structure; if p > 0.05, it is not. Either way the verdict of the plan, read against
  the synthetic nulls fixed before the market data, is unchanged.

Reported, counting for nothing: the mean ΔAUC under each shift and the share of shifts with a
mean ΔAUC at least as high as the market's (-0.026); the 5, 50 and 95 % quantiles of S under the
shifts.

Each shift is saved to results/early_warning_circular/shift_<k>.json as it finishes, and a rerun
skips the shifts already saved.

Usage:
    python -m scripts.early_warning_circular                    # synthetic dry run, no market data
    python -m scripts.early_warning_circular --data frozen      # every shift, then the summary
    python -m scripts.early_warning_circular --summarize        # -> results/early_warning_circular.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.early_warning import GAP, SEEDS, balanced_log_loss, build, market_episodes, mc_p
from scripts.early_warning_rebound import auc, synthetic_setting
from src.classify import make_random_forest
from src.early_warning import leave_one_episode_out, load_frozen_indices
from src.features import stack_features

N_SHIFTS, MIN_SHIFT = 99, 20
ALPHA = 0.05
OUT = Path("results/early_warning_circular")
SUMMARY = Path("results/early_warning_circular.json")


def shifts(n: int, n_shifts: int = N_SHIFTS, min_shift: int = MIN_SHIFT) -> np.ndarray:
    """``n_shifts`` shifts evenly spaced from ``min_shift`` to ``n - min_shift``, in whole windows."""
    return np.unique(np.round(np.linspace(min_shift, n - min_shift, n_shifts)).astype(int))


def shifted(gk: np.ndarray, k: int) -> np.ndarray:
    """Row i takes the topology of window i - k (mod n)."""
    return np.roll(np.asarray(gk), int(k), axis=0)


def reading(p: float | None) -> str:
    if p is None:
        return "not computable"
    if p <= ALPHA:
        return "the gain from topology on market data is unusual for topology with the market's own structure"
    return "the gain from topology on market data is not unusual for topology with the market's own structure"


def baseline_predictions(data: dict, seeds, make_model) -> list:
    """Per held-out block, the probabilities of the forest on the baselines for each seed (None for
    a block that cannot be scored). They do not depend on the shift."""
    y, block, X = data["y"], data["block"], data["sets"]["baselines"]
    out = []
    for train, test in leave_one_episode_out(block, y, GAP):
        if len(set(y[train].tolist())) < 2 or len(set(y[test].tolist())) < 2:
            out.append(None)
            continue
        out.append([make_model(s).fit(X[train], y[train]).predict_proba(X[test])[:, 1] for s in seeds])
    return out


def statistic(data: dict, gk: np.ndarray, base_preds: list, seeds, make_model) -> dict:
    """S and the mean ΔAUC of topology plus the baselines against the baselines, with the given
    topology block, as scripts.early_warning.compare computes them."""
    y, block = data["y"], data["block"]
    X = stack_features(gk, data["sets"]["baselines"])           # the plan's column order
    d_ll, d_auc = [], []
    for (train, test), pbs in zip(leave_one_episode_out(block, y, GAP), base_preds):
        if pbs is None:
            continue
        yt = y[test]
        ll, au = [], []
        for s, pb in zip(seeds, pbs):
            pc = make_model(s).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
            ll.append(balanced_log_loss(yt, pb) - balanced_log_loss(yt, pc))
            au.append(auc(yt, pc) - auc(yt, pb))
        d_ll.append(float(np.mean(ll)))
        d_auc.append(float(np.mean(au)))
    return {"S": float(np.mean(d_ll)), "dAUC": float(np.mean(d_auc)), "per block S": d_ll, "per block dAUC": d_auc}


def run(prices, episodes, n_shifts: int = N_SHIFTS, seeds=SEEDS, make_model=make_random_forest,
        out: Path | None = None) -> dict:
    """The unshifted statistic and the statistic under every shift; with ``out``, each shift is
    saved as it finishes and the shifts already saved are skipped."""
    t0 = time.time()
    data = build(prices, episodes)
    gk = data["sets"]["gk"]
    ks = shifts(len(gk), n_shifts)
    base_preds = baseline_predictions(data, seeds, make_model)
    res = {"n_windows": int(len(gk)), "shifts": [int(k) for k in ks], "by shift": {}}
    for k in [0, *[int(k) for k in ks]]:
        path = None if out is None else out / f"shift_{k}.json"
        if path is not None and path.exists():
            res["by shift"][k] = json.loads(path.read_text())
            continue
        r = {"shift": k, **statistic(data, shifted(gk, k), base_preds, seeds, make_model)}
        res["by shift"][k] = r
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(r, indent=1))
            print(f"[ok] shift {k:5d}  S = {r['S']:+.4f}  dAUC = {r['dAUC']:+.4f}  ({time.time() - t0:.0f} s)", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def summarize(by_shift: dict, ks, market_path: str | None = None) -> dict:
    """p of the unshifted S against the shifts, the reading and the reported quantities."""
    s0, d0 = by_shift[0]["S"], by_shift[0]["dAUC"]
    s_null = np.array([by_shift[int(k)]["S"] for k in ks])
    d_null = np.array([by_shift[int(k)]["dAUC"] for k in ks])
    p = mc_p(s0, s_null)
    out = {"n shifts": int(len(ks)), "shifts": [int(k) for k in ks], "S, unshifted": s0, "dAUC, unshifted": d0,
           "p": p, "reading": reading(p),
           "the verdict of the plan": "unchanged: it is read against the synthetic nulls fixed before the market data",
           "S under the shifts, 5 / 50 / 95 %": [float(q) for q in np.percentile(s_null, [5, 50, 95])],
           "share of shifts with dAUC >= the unshifted": float(np.mean(d_null >= d0)),
           "dAUC under the shifts, 5 / 50 / 95 %": [float(q) for q in np.percentile(d_null, [5, 50, 95])],
           "by shift": {str(k): by_shift[int(k)] for k in [0, *ks]}}
    if market_path is not None:
        ref = json.loads(Path(market_path).read_text())["comparisons"]["primary"]["S"]
        out["reproduces the market run"] = {"S": ref, "abs difference": abs(s0 - ref)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["synthetic", "frozen"], default="synthetic")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    # n_jobs only spreads the trees over the cores: with the same seed the forest is the same
    parallel = lambda s: make_random_forest(s).set_params(n_jobs=-1)      # noqa: E731
    if a.summarize or a.data == "frozen":
        if not a.summarize:
            prices = load_frozen_indices()
            run(prices, market_episodes(prices), make_model=parallel, out=OUT)
        files = {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in OUT.glob("shift_*.json")}
        ks = [k for k in sorted(files) if k != 0]
        res = summarize(files, ks, market_path="results/early_warning/market.json")
        SUMMARY.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "by shift"}, indent=1))
        print(f"[ok] {SUMMARY}")
    else:
        res = run(*synthetic_setting(), n_shifts=5, make_model=parallel)
        summary = summarize(res["by shift"], res["shifts"])
        print(json.dumps({k: v for k, v in summary.items() if k != "by shift"}, indent=1))
