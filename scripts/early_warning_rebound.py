"""Study 2, after the result: why the baselines rank the windows before a peak below calm ones.

Declared here on 2026-12-02, before any of it is computed on market data.

Context. In the early-warning study (docs/early-warning-plan.md; results/early_warning.json), the
forest on the baselines (realised volatility and the correlation and covariance spectra) reaches a
mean ROC-AUC of 0.289 over the nine held-out blocks, below 0.5 in seven of them, while its 5-95 %
range over the synthetic null markets is 0.56-0.83. On the synthetic markets the rebound after each
trough lasts exactly 120 trading days (src/early_warning.py, regime_rows), the zone the labels leave
out (a negative ends at least 120 trading days from every trough), so every synthetic negative is a
calm window.

Hypothesis. On the market, volatility stays high for longer after a trough, so the first negatives
after each trough are still rebound windows. Labelled negative, they are the most volatile negatives,
and a forest fitted on the other episodes learns that high volatility means no peak ahead; in the
held-out episode it then ranks the windows before the peak below the calm ones. This is the
mechanism found for 2008-09 in Study 1 (scripts/rebound_hypothesis.py).

The two predictions, with their thresholds:
1. Pooled over the nine blocks, the median realised volatility of the rebound negatives (those that
   end 120 to 250 trading days after a trough) is higher than that of the positives, which is higher
   than that of the other negatives.
2. Refitted without the rebound negatives in its training sets, nothing else changed (the test
   blocks keep theirs), the forest on the baselines reaches a mean ROC-AUC over the nine blocks of at
   least 0.5.

How they are computed, fixed here. Windows, labels, features, held-out blocks, purge gap and forests
are those of scripts/early_warning.py on the frozen indices: 50-day windows with a step of 5, dated
by their last day; positives end 1 to 60 trading days before a peak; negatives end at least 120
trading days from every peak and every trough and outside every episode; leave one episode out with
a gap of 9 windows; random forests of 300 trees (min_samples_leaf=5, balanced class weights), seeds
0-9. Realised volatility is the mean over the four indices of the standard deviation of the window's
daily log returns.
- A rebound negative is a negative whose last day is at most 250 trading days (about a year) after
  the trough of any episode; every other negative is an "other negative".
- Prediction 1 compares the three medians over all the labelled windows; it holds when both
  inequalities are strict.
- Prediction 2. In each of the nine leave-one-episode-out folds the rebound negatives are removed
  from the training set; the forests on the baselines are refitted with the same seeds and scored on
  the unchanged test block. The prediction holds when the mean over the blocks of the mean over the
  seeds of the ROC-AUC is at least 0.5. With the full training sets this run must reproduce, block by
  block, the forest's AUC of results/early_warning/market.json (mean 0.289).
- Reading. Each prediction holds or not. If both hold, the long rebound accounts for the inversion;
  if both fail, the hypothesis is wrong; if only one holds, that is reported and nothing more is
  concluded. Nothing here changes the verdict of the study.

Reported, counting for nothing: per block, the number of positives and of the two kinds of
negatives, their median volatility, and the ROC-AUC of volatility alone with no model (positives
against all the block's negatives, against its rebound negatives and against its other negatives);
the same pooled over the blocks; the refitted forest's ROC-AUC per block, also scored without the
rebound negatives of the test block; forests trained as in the plan on volatility alone, on the two
spectra without the volatility column and on the correlation spectrum alone (which carries no scale);
and the gain from topology when both forests (the plan's topology plus the baselines, and the
baselines) are trained without the rebound negatives: the ΔAUC per block (mean and standard deviation
over the seeds), the blocks where the mean exceeds the spread, and S, the mean over the blocks of the
decrease in class-balanced log-loss.

Usage:
    python -m scripts.early_warning_rebound                   # synthetic dry run, no market data
    python -m scripts.early_warning_rebound --data frozen     # -> results/early_warning_rebound.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.early_warning import GAP, SEEDS, balanced_log_loss, build, market_episodes
from src.classify import make_random_forest
from src.early_warning import leave_one_episode_out, load_frozen_indices, synthetic_indices

REBOUND_WITHIN = 250                       # trading days after a trough: about a year
AUC_AT_LEAST = 0.5                         # prediction 2
BASE, TOPO = "baselines", "gk + baselines"
GROUPS = ("positives", "rebound negatives", "other negatives")


def rebound_negatives(end, y, episodes, within: int = REBOUND_WITHIN) -> np.ndarray:
    """The negatives whose last day is at most ``within`` trading days after the trough of any
    episode (rows of the returns, as ``end`` and ``episodes``)."""
    end, y = np.asarray(end), np.asarray(y)
    after = np.zeros(len(end), dtype=bool)
    for _, trough in episodes:
        after |= (end > trough) & (end - trough <= within)
    return (y == 0) & after


def auc(y, score) -> float | None:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None


def _median(x) -> float | None:
    return float(np.median(x)) if len(x) else None


def _mean(v) -> float | None:
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def describe(vol, y, reb) -> dict:
    """Counts and median volatility of the positives and of the two kinds of negatives, and the
    ROC-AUC of volatility alone, with no model, of the positives against each set of negatives."""
    vol, y, reb = np.asarray(vol), np.asarray(y), np.asarray(reb)
    masks = {"positives": y == 1, "rebound negatives": reb, "other negatives": (y == 0) & ~reb}
    out = {"n": {g: int(m.sum()) for g, m in masks.items()},
           "median volatility": {g: _median(vol[m]) for g, m in masks.items()},
           "AUC of volatility, no model": {}}
    for name, neg in (("all negatives", y == 0), ("rebound negatives", masks["rebound negatives"]),
                      ("other negatives", masks["other negatives"])):
        keep = masks["positives"] | neg
        out["AUC of volatility, no model"][name] = auc(y[keep], vol[keep])
    return out


def first_prediction(medians: dict) -> bool | None:
    m = [medians[g] for g in ("rebound negatives", "positives", "other negatives")]
    return None if None in m else bool(m[0] > m[1] > m[2])


def reading(first: bool | None, second: bool | None) -> str:
    if first is None or second is None:
        return "not computable"
    if first and second:
        return "both predictions hold: the long rebound accounts for the inversion"
    if not first and not second:
        return "both predictions fail: the hypothesis is wrong"
    return f"only prediction {1 if first else 2} holds: reported, nothing more is concluded"


def run(prices: pd.DataFrame, episodes: list[tuple[int, int]], seeds=SEEDS,
        make_model=make_random_forest) -> dict:
    t0 = time.time()
    data = build(prices, episodes)
    y, block, end, sets = data["y"], data["block"], data["end"], data["sets"]
    n_assets = prices.shape[1]
    vol = sets["volatility"][:, 0]
    reb = rebound_negatives(end, y, episodes)
    plan_sets = {"baselines": sets[BASE], "volatility": sets["volatility"],
                 "spectra without volatility": sets[BASE][:, 1:],
                 "correlation spectrum": sets[BASE][:, 1:1 + n_assets]}
    days = prices.index[1:]                                  # rows of the returns
    labelled = y >= 0
    blocks = []
    for e, (train, test) in enumerate(leave_one_episode_out(block, y, GAP)):
        yt = y[test]
        peak, trough = episodes[e]
        rec = {"episode": e, "peak": str(days[peak].date()), "trough": str(days[trough].date()),
               "description": describe(vol[test], yt, reb[test])}
        if len(set(y[train].tolist())) < 2 or len(set(yt.tolist())) < 2:
            rec["scorable"] = False
            blocks.append(rec)
            continue
        rec["scorable"] = True
        lean = train[~reb[train]]                            # the training set without rebound negatives
        keep = ~reb[test]                                    # the test block without its rebound negatives
        rec["n_train"], rec["n_train without the rebound negatives"] = int(len(train)), int(len(lean))
        plan = {}
        for name, X in plan_sets.items():
            plan[name] = [auc(yt, make_model(s).fit(X[train], y[train]).predict_proba(X[test])[:, 1])
                          for s in seeds]
        rec["AUC, plan's training"] = {name: _mean(v) for name, v in plan.items()}
        rec["AUC per seed, plan's training, baselines"] = plan["baselines"]
        refit = {"AUC": [], "AUC without the rebound negatives of the block": [], "dAUC": [], "dLL": []}
        for s in seeds:
            pb = make_model(s).fit(sets[BASE][lean], y[lean]).predict_proba(sets[BASE][test])[:, 1]
            pc = make_model(s).fit(sets[TOPO][lean], y[lean]).predict_proba(sets[TOPO][test])[:, 1]
            ab, ac = auc(yt, pb), auc(yt, pc)
            refit["AUC"].append(ab)
            refit["AUC without the rebound negatives of the block"].append(auc(yt[keep], pb[keep]))
            refit["dAUC"].append(None if ab is None or ac is None else ac - ab)
            refit["dLL"].append(balanced_log_loss(yt, pb) - balanced_log_loss(yt, pc))
        d = [x for x in refit["dAUC"] if x is not None]
        rec["refit without the rebound negatives"] = {
            "AUC": _mean(refit["AUC"]),
            "AUC without the rebound negatives of the block": _mean(refit["AUC without the rebound negatives of the block"]),
            "topology dAUC": _mean(d), "topology dAUC sd": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
            "topology dLL": _mean(refit["dLL"]), "per seed": refit}
        blocks.append(rec)
    scored = [b for b in blocks if b["scorable"]]
    pooled = describe(vol[labelled], y[labelled], reb[labelled])
    first = first_prediction(pooled["median volatility"])
    refit_mean = _mean([b["refit without the rebound negatives"]["AUC"] for b in scored])
    second = None if refit_mean is None else bool(refit_mean >= AUC_AT_LEAST)
    topo = [b["refit without the rebound negatives"] for b in scored]
    return {
        "setting": {"rebound negatives end at most this many trading days after a trough": REBOUND_WITHIN,
                    "prediction 2, mean AUC at least": AUC_AT_LEAST, "purge gap": GAP, "seeds": list(seeds)},
        "first_day": str(days[0].date()), "last_day": str(days[-1].date()),
        "episodes": [[str(days[p].date()), str(days[t].date())] for p, t in episodes],
        "rebound negatives": [str(data["dates"][i].date()) for i in np.flatnonzero(reb)],
        "pooled": pooled,
        "prediction 1": {"median volatility": pooled["median volatility"], "holds": first},
        "prediction 2": {"mean AUC, plan's training": _mean([b["AUC, plan's training"]["baselines"] for b in scored]),
                         "mean AUC, without the rebound negatives": refit_mean, "holds": second},
        "reading": reading(first, second),
        "plan's training, mean AUC": {name: _mean([b["AUC, plan's training"][name] for b in scored])
                                      for name in plan_sets},
        "refit without the rebound negatives": {
            "mean AUC": refit_mean,
            "mean AUC without the rebound negatives of the blocks": _mean(
                [t["AUC without the rebound negatives of the block"] for t in topo]),
            "topology: S": _mean([t["topology dLL"] for t in topo]),
            "topology: mean dAUC": _mean([t["topology dAUC"] for t in topo]),
            "topology: wins": int(sum(t["topology dAUC"] is not None and t["topology dAUC"] > t["topology dAUC sd"]
                                      for t in topo)),
            "scorable": len(scored)},
        "blocks": blocks,
        "seconds": round(time.time() - t0, 1)}


def check_against_market(res: dict, path: str = "results/early_warning/market.json") -> dict:
    """Largest difference, block by block, between the forest's AUC on the baselines recomputed here
    with the plan's training sets and the one of the market run."""
    market = json.loads(Path(path).read_text())["comparisons"]["primary"]["blocks"]
    ref = {b["episode"]: b["AUC control"] for b in market if b["scorable"]}
    ours = {b["episode"]: b["AUC, plan's training"]["baselines"] for b in res["blocks"] if b["scorable"]}
    if set(ref) != set(ours):
        raise ValueError("the scorable blocks differ from the market run")
    return {"compared": len(ref), "max_abs_difference": float(max(abs(ours[e] - ref[e]) for e in ref))}


def synthetic_setting(seed: int = 0) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """A null synthetic market on 2 400 business days with three episodes, for the dry run."""
    dates = pd.bdate_range("2000-01-03", periods=2400)
    episodes = [(500, 560), (1150, 1200), (1800, 1870)]
    return synthetic_indices(seed, "null", dates, episodes), episodes


def report(res: dict) -> None:
    f = lambda x: "  -  " if x is None else f"{x:.3f}"            # noqa: E731
    pct = lambda x: "  -  " if x is None else f"{100 * x:.2f}%"    # noqa: E731
    p = res["pooled"]
    print("pooled: n " + ", ".join(f"{g} {p['n'][g]}" for g in GROUPS)
          + " | median volatility " + ", ".join(f"{g} {pct(p['median volatility'][g])}" for g in GROUPS))
    print("        AUC of volatility, no model: " + ", ".join(
        f"vs {k} {f(v)}" for k, v in p["AUC of volatility, no model"].items()))
    for b in res["blocks"]:
        d = b["description"]
        line = (f"  {b['peak'][:4]}  n+ {d['n']['positives']:3d}  rebound- {d['n']['rebound negatives']:3d}"
                f"  other- {d['n']['other negatives']:4d}  median vol {pct(d['median volatility']['positives'])}"
                f" / {pct(d['median volatility']['rebound negatives'])} / {pct(d['median volatility']['other negatives'])}"
                f"  AUC vol, no model {f(d['AUC of volatility, no model']['all negatives'])}")
        if b["scorable"]:
            a, r = b["AUC, plan's training"], b["refit without the rebound negatives"]
            line += (f" | forest: baselines {f(a['baselines'])}, volatility {f(a['volatility'])},"
                     f" spectra {f(a['spectra without volatility'])}, correlation {f(a['correlation spectrum'])}"
                     f" | refit {f(r['AUC'])} (without rebound- in the block {f(r['AUC without the rebound negatives of the block'])})"
                     f"  topology dAUC {f(r['topology dAUC'])} ± {f(r['topology dAUC sd'])}")
        print(line)
    p1, p2 = res["prediction 1"], res["prediction 2"]
    m = p1["median volatility"]
    print(f"prediction 1: {pct(m['rebound negatives'])} > {pct(m['positives'])} > {pct(m['other negatives'])}?"
          f" holds = {p1['holds']}")
    before, after = p2["mean AUC, plan's training"], p2["mean AUC, without the rebound negatives"]
    print(f"prediction 2: mean AUC {f(before)} -> {f(after)} >= {AUC_AT_LEAST}? holds = {p2['holds']}")
    print(f"reading: {res['reading']}")
    r = res["refit without the rebound negatives"]
    print(f"refit, topology: S {f(r['topology: S'])}, mean dAUC {f(r['topology: mean dAUC'])},"
          f" wins {r['topology: wins']}/{r['scorable']}")
    if "reproduces the market run" in res:
        print(f"reproduces the market run: {res['reproduces the market run']}")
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
        res["reproduces the market run"] = check_against_market(res)
    else:
        res = run(*synthetic_setting(), make_model=parallel)
    out = Path(a.out or ("results/early_warning_rebound.json" if frozen
                         else "results/early_warning_rebound_dry_run.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    report(res)
    print(f"[ok] {out}")
