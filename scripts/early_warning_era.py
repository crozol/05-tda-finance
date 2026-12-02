"""Study 2, after the result: the era-shift hypothesis.

Declared here on 2026-12-02, before any of it is computed on market data.

Context. The long-rebound hypothesis (scripts/early_warning_rebound.py, declared in 99e60b2,
results in 474ec78) failed its second prediction. Its reported items show that, with no model,
realised volatility ranks the windows before a peak above the negatives of their own block in 5 of
the 9 blocks (ROC-AUC 0.63-0.90) and below them in 4 (0.00-0.31), while the plan's forest on
volatility alone, trained on the other blocks, reaches a mean ROC-AUC of 0.341 and is on the same
side of 0.5 as volatility without a model in only 5 of the 9 blocks: it reverses the ranking in
1998, 2000, 2007 and 2025.

Hypothesis. The level of volatility shifts between eras more than it differs, within an era,
between the windows before a peak and the calm ones. A forest fitted on other eras learns absolute
levels, which put the windows of a held-out era on the wrong side. With the level of each era
removed, the forest should rank the windows of a held-out block as volatility does inside it.
Since that ranking itself points one way in 5 blocks and the other way in 4, the predictions are
about agreement with it, not about the mean ROC-AUC.

The two predictions, with their thresholds:
1. Era level. With each window's volatility divided by the median volatility of all the windows
   of its block, the forest on that volatility alone is on the same side of 0.5 as volatility
   without a model in at least 8 of the 9 blocks (5 of 9 for raw volatility).
2. Past year. With each window's volatility divided by the volatility of the 250 trading days
   before its first day (the past only), the forest on that volatility alone is on the same side
   of 0.5 as volatility without a model in at least 7 of the 9 blocks.

How they are computed, fixed here. Windows, labels, features, held-out blocks, purge gap and forests
are those of scripts/early_warning.py on the frozen indices (50-day windows with a step of 5; leave
one episode out with a gap of 9 windows; random forests of 300 trees, min_samples_leaf=5, balanced
class weights, seeds 0-9). Volatility is the mean over the four indices of the standard deviation of
their daily log returns.
- Era level: each feature divided by its median over every window of the same block, labelled or
  not; no label is used. This uses windows after the peak too: it diagnoses, it does not predict.
- Past year: volatility divided by the mean over the four indices of the standard deviation of
  their daily log returns over the 250 trading days that end the day before the window's first day;
  the covariance eigenvalues divided by the mean over the four indices of their variance over those
  days; the correlation spectrum, which has no scale, unchanged. Windows whose past year would start
  before the first return are left out of everything computed with it, and volatility without a
  model is then recomputed on the same windows.
- "Volatility without a model" is the ROC-AUC of raw volatility, higher ranked as positive, of the
  positives against the negatives of the block. Two ROC-AUCs are on the same side of 0.5 when
  (a - 0.5)(b - 0.5) > 0. The forests' ROC-AUC is the mean over the seeds, per block.
- Reading. Each prediction holds or not. If both hold, the reversal is a transfer of levels between
  eras and the past year is enough to remove it; if only prediction 1 holds, the level of each era
  accounts for the reversal but the past year does not remove it; if only prediction 2 holds, that
  is reported and nothing more is concluded; if both fail, the hypothesis is wrong. Nothing here
  changes the verdict of the study.

Reported, counting for nothing: per block, the forests' ROC-AUC on raw, era-level and past-year
volatility and on the baselines normalised both ways, with their means over the blocks and their
agreement with volatility without a model; volatility without a model in its past-year form, per
block; and the gain from topology with every feature normalised by the era level (topology plus the
baselines against the baselines): the ΔAUC per block (mean and standard deviation over the seeds),
the blocks where the mean exceeds the spread, and S, the mean over the blocks of the decrease in
class-balanced log-loss. The run must reproduce, block by block, the forest on raw volatility of
results/early_warning_rebound.json.

Usage:
    python -m scripts.early_warning_era                   # synthetic dry run, no market data
    python -m scripts.early_warning_era --data frozen     # -> results/early_warning_era.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.early_warning import GAP, SEEDS, WINDOW, balanced_log_loss, build, market_episodes
from scripts.early_warning_rebound import auc, synthetic_setting
from src.classify import make_random_forest
from src.data import log_returns
from src.early_warning import leave_one_episode_out, load_frozen_indices

PAST = 250                                   # trading days before the window's first day
AGREE_ERA, AGREE_PAST = 8, 7                 # predictions 1 and 2, blocks out of nine
BASE, TOPO = "baselines", "gk + baselines"


def era_normalise(X, block) -> np.ndarray:
    """Each column divided by its median over the windows of the same block, labelled or not."""
    block = np.asarray(block)
    X = np.asarray(X, dtype=float).reshape(len(block), -1)
    out = np.empty_like(X)
    for b in np.unique(block):
        m = block == b
        out[m] = X[m] / np.median(X[m], axis=0)
    return out


def past_year_scales(returns, end, window: int = WINDOW, past: int = PAST) -> tuple[np.ndarray, np.ndarray]:
    """For each window, the mean over the assets of the standard deviation, and of the variance, of
    the daily returns of the ``past`` rows that end the row before its first one; NaN when the data
    do not reach that far back."""
    r = np.asarray(returns, dtype=float)
    sd, var = np.full(len(end), np.nan), np.full(len(end), np.nan)
    for i, e in enumerate(np.asarray(end)):
        first = int(e) - window + 1
        if first - past < 0:
            continue
        seg = r[first - past:first]
        sd[i], var[i] = seg.std(axis=0, ddof=1).mean(), seg.var(axis=0, ddof=1).mean()
    return sd, var


def agreement(a, b) -> int:
    """How many pairs of ROC-AUCs fall on the same side of 0.5 (a missing value never agrees)."""
    return int(sum(x is not None and y is not None and (x - 0.5) * (y - 0.5) > 0 for x, y in zip(a, b)))


def reading(first: bool | None, second: bool | None) -> str:
    if first is None or second is None:
        return "not computable"
    if first and second:
        return "both predictions hold: the reversal is a transfer of levels between eras, and the past year removes it"
    if first:
        return "only prediction 1 holds: the level of each era accounts for the reversal; the past year does not remove it"
    if second:
        return "only prediction 2 holds: reported, nothing more is concluded"
    return "both predictions fail: the hypothesis is wrong"


def _mean(v) -> float | None:
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _forest_auc(X, y, train, test, seeds, make_model) -> tuple[float | None, list]:
    scores = [make_model(s).fit(X[train], y[train]).predict_proba(X[test])[:, 1] for s in seeds]
    return _mean([auc(y[test], p) for p in scores]), scores


def run(prices: pd.DataFrame, episodes: list[tuple[int, int]], seeds=SEEDS,
        make_model=make_random_forest) -> dict:
    t0 = time.time()
    data = build(prices, episodes)
    y, block, end, sets = data["y"], data["block"], data["end"], data["sets"]
    n_assets = prices.shape[1]
    vol = sets["volatility"]
    base = sets[BASE]                                   # volatility | correlation spectrum | covariance spectrum
    corr = base[:, 1:1 + n_assets]
    cov = base[:, 1 + n_assets:]
    sd, var = past_year_scales(log_returns(prices).to_numpy(), end)
    has_past = ~np.isnan(sd)
    y_past = np.where(has_past, y, -1)                  # windows without a past year are left out
    safe_sd, safe_var = np.where(has_past, sd, 1.0), np.where(has_past, var, 1.0)
    feats = {
        "raw volatility": (vol, y),
        "era-level volatility": (era_normalise(vol, block), y),
        "past-year volatility": (vol / safe_sd[:, None], y_past),
        "era-level baselines": (era_normalise(base, block), y),
        "past-year baselines": (np.column_stack([vol / safe_sd[:, None], corr, cov / safe_var[:, None]]), y_past),
    }
    topo_era = era_normalise(sets[TOPO], block)
    base_era = feats["era-level baselines"][0]
    days = prices.index[1:]
    splits = {"all": list(leave_one_episode_out(block, y, GAP)),
              "past": list(leave_one_episode_out(block, y_past, GAP))}
    blocks = []
    for e in range(len(splits["all"])):
        (train, test), (train_p, test_p) = splits["all"][e], splits["past"][e]
        peak, trough = episodes[e]
        rec = {"episode": e, "peak": str(days[peak].date()), "trough": str(days[trough].date()),
               "volatility, no model": auc(y[test], vol[test, 0]),
               "volatility, no model, windows with a past year": auc(y_past[test_p], vol[test_p, 0]),
               "past-year volatility, no model": auc(y_past[test_p], (vol[:, 0] / safe_sd)[test_p]),
               "n test, windows with a past year": int(len(test_p)), "forests": {}}
        if len(set(y[train].tolist())) < 2 or len(set(y[test].tolist())) < 2:
            rec["scorable"] = False
            blocks.append(rec)
            continue
        rec["scorable"] = True
        for name, (X, yy) in feats.items():
            tr, te = (train_p, test_p) if yy is y_past else (train, test)
            rec["forests"][name] = _forest_auc(X, yy, tr, te, seeds, make_model)[0]
        d_auc, d_ll = [], []
        yt = y[test]
        for s in seeds:
            pb = make_model(s).fit(base_era[train], y[train]).predict_proba(base_era[test])[:, 1]
            pc = make_model(s).fit(topo_era[train], y[train]).predict_proba(topo_era[test])[:, 1]
            ab, ac = auc(yt, pb), auc(yt, pc)
            d_auc.append(None if ab is None or ac is None else ac - ab)
            d_ll.append(balanced_log_loss(yt, pb) - balanced_log_loss(yt, pc))
        d = [x for x in d_auc if x is not None]
        rec["topology, era level"] = {"dAUC": _mean(d), "dAUC sd": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
                                      "dLL": _mean(d_ll), "per seed dAUC": d_auc, "per seed dLL": d_ll}
        blocks.append(rec)
    scored = [b for b in blocks if b["scorable"]]
    ref_all = [b["volatility, no model"] for b in scored]
    ref_past = [b["volatility, no model, windows with a past year"] for b in scored]
    forests = {name: {"mean AUC": _mean([b["forests"][name] for b in scored]),
                      "agreement with volatility without a model": agreement(
                          [b["forests"][name] for b in scored],
                          ref_past if name.startswith("past-year") else ref_all)}
               for name in feats}
    agree_era = forests["era-level volatility"]["agreement with volatility without a model"]
    agree_past = forests["past-year volatility"]["agreement with volatility without a model"]
    first = bool(agree_era >= AGREE_ERA) if len(scored) else None
    second = bool(agree_past >= AGREE_PAST) if len(scored) else None
    topo = [b["topology, era level"] for b in scored]
    return {
        "setting": {"past, trading days": PAST, "prediction 1, at least": AGREE_ERA,
                    "prediction 2, at least": AGREE_PAST, "purge gap": GAP, "seeds": list(seeds)},
        "first_day": str(days[0].date()), "last_day": str(days[-1].date()),
        "episodes": [[str(days[p].date()), str(days[t].date())] for p, t in episodes],
        "windows without a past year": int((~has_past).sum()),
        "labelled windows without a past year": int(((y >= 0) & ~has_past).sum()),
        "prediction 1": {"agreement, raw volatility": forests["raw volatility"]["agreement with volatility without a model"],
                         "agreement, era-level volatility": agree_era, "holds": first},
        "prediction 2": {"agreement, past-year volatility": agree_past, "holds": second},
        "reading": reading(first, second),
        "forests": forests,
        "topology, era level": {"S": _mean([t["dLL"] for t in topo]), "mean dAUC": _mean([t["dAUC"] for t in topo]),
                                "wins": int(sum(t["dAUC"] is not None and t["dAUC"] > t["dAUC sd"] for t in topo)),
                                "scorable": len(scored)},
        "blocks": blocks,
        "seconds": round(time.time() - t0, 1)}


def check_against_rebound(res: dict, path: str = "results/early_warning_rebound.json") -> dict:
    """Largest difference, block by block, between the forest on raw volatility recomputed here and
    the one of the long-rebound run."""
    ref = {b["episode"]: b["AUC, plan's training"]["volatility"]
           for b in json.loads(Path(path).read_text())["blocks"] if b["scorable"]}
    ours = {b["episode"]: b["forests"]["raw volatility"] for b in res["blocks"] if b["scorable"]}
    if set(ref) != set(ours):
        raise ValueError("the scorable blocks differ from the long-rebound run")
    return {"compared": len(ref), "max_abs_difference": float(max(abs(ours[e] - ref[e]) for e in ref))}


def report(res: dict) -> None:
    f = lambda x: "  -  " if x is None else f"{x:.3f}"            # noqa: E731
    names = list(res["forests"])
    print(f"windows without a past year: {res['windows without a past year']}"
          f" ({res['labelled windows without a past year']} labelled)")
    for b in res["blocks"]:
        line = (f"  {b['peak'][:4]}  volatility, no model {f(b['volatility, no model'])}"
                f" (with a past year {f(b['volatility, no model, windows with a past year'])},"
                f" past-year form {f(b['past-year volatility, no model'])})")
        if b["scorable"]:
            line += " | " + ", ".join(f"{n} {f(b['forests'][n])}" for n in names)
            t = b["topology, era level"]
            line += f" | topology dAUC {f(t['dAUC'])} ± {f(t['dAUC sd'])}"
        print(line)
    for n, v in res["forests"].items():
        print(f"{n:22s} mean AUC {f(v['mean AUC'])}, agrees with volatility without a model in "
              f"{v['agreement with volatility without a model']} blocks")
    p1, p2 = res["prediction 1"], res["prediction 2"]
    print(f"prediction 1: era level agrees in {p1['agreement, era-level volatility']} (raw {p1['agreement, raw volatility']})"
          f" >= {AGREE_ERA}? holds = {p1['holds']}")
    print(f"prediction 2: past year agrees in {p2['agreement, past-year volatility']} >= {AGREE_PAST}? holds = {p2['holds']}")
    print(f"reading: {res['reading']}")
    t = res["topology, era level"]
    print(f"topology, era level: S {f(t['S'])}, mean dAUC {f(t['mean dAUC'])}, wins {t['wins']}/{t['scorable']}")
    if "reproduces the long-rebound run" in res:
        print(f"reproduces the long-rebound run: {res['reproduces the long-rebound run']}")
    print(f"({res['seconds']} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["synthetic", "frozen"], default="synthetic")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    frozen = a.data == "frozen"
    # n_jobs only spreads the trees over the cores: with the same seed the forest is the same
    parallel = lambda s: make_random_forest(s).set_params(n_jobs=-1)      # noqa: E731
    if frozen:
        prices = load_frozen_indices()
        res = run(prices, market_episodes(prices), make_model=parallel)
        res["reproduces the long-rebound run"] = check_against_rebound(res)
    else:
        res = run(*synthetic_setting(), make_model=parallel)
    out = Path(a.out or ("results/early_warning_era.json" if frozen else "results/early_warning_era_dry_run.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    report(res)
    print(f"[ok] {out}")
