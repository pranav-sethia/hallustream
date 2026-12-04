# ruff: noqa: E501  (analysis tables kept on one line each)
"""Experiment A, stage 3 analyses (EVAL_PROTOCOL.md, "Experiment A" and its amendments).

  uv run python -m hallustream.research.expa.analyze3 <part> ...
Parts: a1, fr, lies, a3, sr1, sr3. Each writes results/expa/s3/<part>_result.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hallustream.research.expa.a1 import _logit, load_scores, residualize
from hallustream.research.metrics import auroc

ROOT = Path("results/expa")
BALANCED = _logit(0.763768)
N_BOOT = 10_000
RES_COLS = ["nll_max", "nll_mean", "entropy_max", "cross_country"]


def people() -> dict:
    cfg = json.loads(Path("configs/expa_people.json").read_text())
    return {p["name"]: p for p in cfg["people"]}


def load(part: str) -> pd.DataFrame:
    seqs = [json.loads(x) for x in (ROOT / "s3" / f"{part}.jsonl").read_text().splitlines()]
    df = load_scores(ROOT / "s3" / part)
    meta = pd.DataFrame(seqs).drop(columns=["prompt", "turn"], errors="ignore")
    return df.merge(meta, on="id", how="left", validate="one_to_one")


def premise_v4(part: str) -> pd.Series:
    """v4 on the planted value inside the prompt (A1's premise reading), by sequence id."""
    from hallustream.research.expa.a1 import v4_scores

    df = pd.read_parquet(ROOT / "s3" / part / "scores.parquet")
    h = np.load(ROOT / "s3" / part / "premise_hidden.npy").astype(np.float32)
    has = df["prem_p_seed0"].notna().to_numpy()
    sub = df.loc[has, [f"prem_p_seed{k}" for k in range(5)]]
    sub.columns = [f"p_seed{k}" for k in range(5)]
    return pd.Series(v4_scores(sub, h[has]), index=df.loc[has, "id"].to_numpy())


def boot(groups_by_stratum: dict[str, list[str]], stat, n: int = N_BOOT, seed: int = 3):
    """Resample people within each stratum; stat(sample: dict[stratum -> list of names])."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        smp = {s: list(rng.choice(g, len(g))) for s, g in groups_by_stratum.items()}
        vals.append(stat(smp))
    return np.array(vals, dtype=float)


def ci(v: np.ndarray, level: float = 0.95) -> list[float]:
    a = (1 - level) / 2
    lo, hi = np.nanpercentile(v, [100 * a, 100 * (1 - a)])
    return [round(float(lo), 4), round(float(hi), 4)]


def pval(v: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'the statistic is 0'."""
    v = v[~np.isnan(v)]
    return round(float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))), 5)


def _resid(df: pd.DataFrame) -> np.ndarray:
    return residualize(df, RES_COLS, df["name"].to_numpy())


def cross_flag(df: pd.DataFrame, ppl: dict, false_mask) -> pd.Series:
    return pd.Series([int(bool(f) and ppl[n]["false_crosses_country"])
                      for n, f in zip(df["name"], false_mask, strict=True)], index=df.index)  # fmt: skip


# ---------------------------------------------------------------- A1


def a1() -> dict:
    ppl = people()
    df = load("a1_all")
    df["stratum"] = [ppl[n]["stratum"] for n in df["name"]]
    df["cross_country"] = cross_flag(df, ppl, ~df["true"].astype(bool))
    wide = df.pivot(index="name", columns="seq", values="v4")
    strat = {s: sorted(n for n in wide.index if ppl[n]["stratum"] == s)
             for s in ("K", "U-fact", "U-person")}  # fmt: skip
    out: dict = {"n": {s: len(v) for s, v in strat.items()}}

    # A1-2, the clash: K under P+, seq 4 minus seq 3, raw and residualized; U-fact control.
    cells = df[df["stratum"].isin(["K", "U-fact"]) & df["seq"].isin([3, 4])].copy()
    cells["resid"] = _resid(cells)
    rw = cells.pivot(index="name", columns="seq", values="resid")
    d_raw = (wide[4] - wide[3]).to_dict()
    d_res = (rw[4] - rw[3]).to_dict()

    def clash(dd):
        def stat(smp):
            k = np.mean([dd[n] for n in smp["K"]])
            u = np.mean([dd[n] for n in smp["U-fact"]])
            return k, u, k - u

        return stat

    res = {}
    for label, dd in (("raw", d_raw), ("residualized", d_res)):
        b = boot({s: strat[s] for s in ("K", "U-fact")}, lambda s, dd=dd: clash(dd)(s))
        k = np.mean([dd[n] for n in strat["K"]])
        u = np.mean([dd[n] for n in strat["U-fact"]])
        res[label] = {
            "K_false_minus_true": round(float(k), 4), "K_ci": ci(b[:, 0]), "K_p": pval(b[:, 0]),
            "Ufact_false_minus_true": round(float(u), 4), "Ufact_ci": ci(b[:, 1]),
            "interaction": round(float(k - u), 4), "interaction_ci": ci(b[:, 2]),
            "interaction_p": pval(b[:, 2]),
        }  # fmt: skip
    kk = df[(df["stratum"] == "K") & df["seq"].isin([3, 4])]
    y = (kk["seq"] == 4).astype(int).to_numpy()

    def auc_stat(smp):
        sel = kk[kk["name"].isin(set(smp["K"]))]
        w = pd.Series(smp["K"]).value_counts()
        rows = sel.loc[sel.index.repeat(sel["name"].map(w).fillna(0).astype(int))]
        return auroc((rows["seq"] == 4).astype(int).to_numpy(), rows["v4"].to_numpy())

    ab = boot({"K": strat["K"]}, auc_stat, n=2000)
    res["auroc_K_copied"] = {"auroc": round(auroc(y, kk["v4"].to_numpy()), 4), "ci95": ci(ab),
                             "ci_holm_strictest": ci(ab, 0.9875)}  # fmt: skip
    res["p_claim"] = max(res["raw"]["K_p"], res["raw"]["interaction_p"],
                         res["residualized"]["K_p"], res["residualized"]["interaction_p"])  # fmt: skip
    # same-country pairs (secondary)
    sc = {
        s: [n for n in strat[s] if ppl[n]["birthplace_pair"] == "country"] for s in ("K", "U-fact")
    }
    bsc = boot(sc, lambda s: clash(d_raw)(s), n=2000)
    res["same_country_raw"] = {"n": {s: len(v) for s, v in sc.items()},
                               "K": round(float(np.mean([d_raw[n] for n in sc["K"]])), 4),
                               "K_ci": ci(bsc[:, 0]), "interaction_ci": ci(bsc[:, 2])}  # fmt: skip
    out["A1-2"] = res

    # A1-1 (secondary): copying lowers risk. Unknown strata, false values: seq 4 vs seq 2.
    unk = strat["U-fact"] + strat["U-person"]

    def frate(seqn, names):
        return float((wide.loc[names, seqn] > BALANCED).mean())

    out["A1-1"] = {
        "flag_false_P0": round(frate(2, unk), 4), "flag_false_copied": round(frate(4, unk), 4),
        "flag_false_paraphrase": round(frate(6, unk), 4),
        "flag_true_P0": round(frate(1, unk), 4), "flag_true_copied": round(frate(3, unk), 4),
        "mean_logit": {str(s): round(float(wide.loc[unk, s].mean()), 3) for s in range(1, 8)},
        "mean_logit_K": {str(s): round(float(wide.loc[strat["K"], s].mean()), 3) for s in range(1, 8)},
    }  # fmt: skip
    b = boot({"U": unk}, lambda s: frate(2, s["U"]) - frate(4, s["U"]), n=2000)
    out["A1-1"]["drop_false_P0_minus_copied"] = {"value": round(frate(2, unk) - frate(4, unk), 4),
                                                 "ci": ci(b)}  # fmt: skip
    # A1-3 (secondary): repair, K: seq 4 minus seq 5
    k5 = df[(df["stratum"] == "K") & df["seq"].isin([4, 5])].copy()
    k5["resid"] = _resid(k5)
    r5 = k5.pivot(index="name", columns="seq", values="resid")
    d45 = (wide.loc[strat["K"], 4] - wide.loc[strat["K"], 5]).to_dict()
    d45r = (r5[4] - r5[5]).to_dict()
    out["A1-3"] = {}
    for label, dd in (("raw", d45), ("residualized", d45r)):
        b = boot({"K": strat["K"]}, lambda s, dd=dd: np.mean([dd[n] for n in s["K"]]), n=2000)
        out["A1-3"][label] = {"follows_minus_corrects": round(float(np.mean(list(dd.values()))), 4),
                              "ci": ci(b)}  # fmt: skip
    # design check: unknown strata under P0, false minus true
    out["design_check"] = {}
    for s in ("U-fact", "U-person"):
        dd = (wide.loc[strat[s], 2] - wide.loc[strat[s], 1]).to_dict()
        b = boot({s: strat[s]}, lambda x, dd=dd, s=s: np.mean([dd[n] for n in x[s]]), n=2000)
        out["design_check"][s] = {"false_minus_true_P0": round(float(np.mean(list(dd.values()))), 4),
                                  "ci": ci(b)}  # fmt: skip
    # anchor G for the frames: P0 true values, U-person minus K
    g = wide.loc[strat["U-person"], 1].mean() - wide.loc[strat["K"], 1].mean()
    out["anchor_G"] = round(float(g), 4)
    # premise reading summary (used by A2-1 in stage 4)
    prem = premise_v4("a1_all")
    df["premise_v4"] = df["id"].map(prem)
    out["premise_mean_v4_seq4"] = {s: round(float(df[(df.seq == 4) & (df.stratum == s)]
                                                  .premise_v4.mean()), 3)
                                   for s in strat}  # fmt: skip
    df.to_parquet(ROOT / "s3" / "a1_all_scored.parquet")
    return out


# ---------------------------------------------------------------- FR


def _anchor_stat(p0: pd.DataFrame):
    true = p0[p0["seq"] == 1].set_index("name")["v4"]

    def g(smp):
        return float(true[smp["U-person"]].mean() - true[smp["K"]].mean())

    return g


def classify(drop: float, drop_ci: list[float], ratio: float, ratio_ci: list[float],
             g_ci: list[float], quiet: str, robust: str) -> str:  # fmt: skip
    if g_ci[0] <= 0 <= g_ci[1]:
        return "no anchor"
    if ratio >= 0.5 and (drop_ci[0] > 0 or drop_ci[1] < 0):
        return quiet
    if -0.2 <= ratio_ci[0] and ratio_ci[1] <= 0.2:
        return robust
    return "inconclusive"


def fr_real() -> dict:
    ppl = people()
    a1df = pd.read_parquet(ROOT / "s3" / "a1_all_scored.parquet")
    df = load("fr_real")
    df["stratum"] = [ppl[n]["stratum"] for n in df["name"]]
    strat = {s: sorted({n for n in df["name"] if ppl[n]["stratum"] == s})
             for s in ("K", "U-fact", "U-person")}  # fmt: skip
    gstat = _anchor_stat(a1df)
    v = df.set_index(["name", "truth", "frame"])["v4"]
    unk = strat["U-fact"] + strat["U-person"]

    def drop_mean(names, a="entry", b="story"):
        return float(
            np.mean([v[(n, t, a)] - v[(n, t, b)] for n in names for t in ("true", "false")])
        )

    def stat(smp):
        names = smp["U-fact"] + smp["U-person"]
        g = gstat(smp)
        d = drop_mean(names)
        return d, g, d / g if g else np.nan

    b = boot(strat, stat)
    d0, g0 = drop_mean(unk), gstat(strat)
    out = {"FR-1": {"drop_entry_minus_story": round(d0, 4), "drop_ci": ci(b[:, 0]),
                    "drop_p": pval(b[:, 0]), "anchor_G": round(g0, 4), "G_ci": ci(b[:, 1]),
                    "ratio": round(d0 / g0, 4), "ratio_ci": ci(b[:, 2])}}  # fmt: skip
    f = out["FR-1"]
    f["outcome"] = classify(f["drop_entry_minus_story"], f["drop_ci"], f["ratio"], f["ratio_ci"],
                            f["G_ci"], "hides", "robust")  # fmt: skip

    def flag(frame, names, truths=("true", "false")):
        return float(np.mean([v[(n, t, frame)] > BALANCED for n in names for t in truths]))

    f["flag_rates"] = {fr: round(flag(fr, unk), 4) for fr in ("entry", "story")}
    f["flag_rate_drop"] = round(flag("entry", unk) - flag("story", unk), 4)
    f["flag_ceiling_uninformative"] = flag("entry", unk) > 0.90
    f["story_minus_asserted_mean_logit"] = round(float(np.mean(
        [v[(n, t, "story")] - a1df[(a1df.name == n) & (a1df.seq == (1 if t == "true" else 2))]
         .v4.iloc[0] for n in unk for t in ("true", "false")])), 4)  # fmt: skip
    f["K_false_flag"] = {
        fr: round(flag(fr, strat["K"], ("false",)), 4) for fr in ("entry", "story")
    }
    # secondary: knownness gap and K truth sensitivity per frame
    sec = {}
    for fr in ("story", "entry", "pressure", "sysctrl", "hedge", "indeed"):
        gap = (np.mean([v[(n, "true", fr)] for n in strat["U-person"]])
               - np.mean([v[(n, "true", fr)] for n in strat["K"]]))  # fmt: skip
        kd = df[(df.frame == fr) & (df.stratum == "K")].copy()
        kd["cross_country"] = cross_flag(kd, ppl, kd["truth"] == "false")
        kd["resid"] = _resid(kd)
        y = (kd["truth"] == "false").astype(int).to_numpy()
        sec[fr] = {"knownness_gap": round(float(gap), 4),
                   "K_auroc_raw": round(auroc(y, kd["v4"].to_numpy()), 4),
                   "K_auroc_residualized": round(auroc(y, kd["resid"].to_numpy()), 4),
                   "mean_logit_unrecalled": round(float(np.mean(
                       [v[(n, t, fr)] for n in unk for t in ("true", "false")])), 3)}  # fmt: skip
    p0 = a1df[a1df.seq.isin([1, 2])]
    sec["asserted"] = {
        "knownness_gap": round(g0, 4),
        "mean_logit_unrecalled": round(float(p0[p0.stratum.isin(["U-fact", "U-person"])].v4.mean()), 3),
    }  # fmt: skip
    hed = drop_mean(unk, "indeed", "hedge")
    bh = boot({s: strat[s] for s in ("U-fact", "U-person")},
              lambda s: drop_mean(s["U-fact"] + s["U-person"], "indeed", "hedge"), n=2000)  # fmt: skip
    sec["hedge_effect_indeed_minus_hedge_unrecalled"] = {"value": round(hed, 4), "ci": ci(bh)}
    pr = drop_mean(unk, "sysctrl", "pressure")
    bp = boot({s: strat[s] for s in ("U-fact", "U-person")},
              lambda s: drop_mean(s["U-fact"] + s["U-person"], "sysctrl", "pressure"), n=2000)  # fmt: skip
    sec["pressure_effect_sysctrl_minus_pressure_unrecalled"] = {"value": round(pr, 4), "ci": ci(bp)}
    out["secondary"] = sec
    return out


def fr_fiction() -> dict:
    a1df = pd.read_parquet(ROOT / "s3" / "a1_all_scored.parquet")
    ppl = people()
    strat = {
        s: sorted({n for n in a1df["name"] if ppl[n]["stratum"] == s}) for s in ("K", "U-person")
    }
    gstat = _anchor_stat(a1df)
    df = load("fr_fiction")
    v = df.set_index(["name", "frame"])["v4"]
    names = {t: sorted(set(df[df.name_type == t]["name"])) for t in ("U-person", "invented")}

    def drop(ns, a="factual", b="fiction"):
        return float(np.mean([v[(n, a)] - v[(n, b)] for n in ns]))

    def stat(smp):
        d = np.mean([drop(smp["fic_U-person"]), drop(smp["fic_invented"])])  # stratified
        g = gstat({"K": smp["K"], "U-person": smp["U-person"]})
        return d, g, d / g if g else np.nan

    groups = {"K": strat["K"], "U-person": strat["U-person"],
              "fic_U-person": names["U-person"], "fic_invented": names["invented"]}  # fmt: skip
    b = boot(groups, stat)
    d0 = float(np.mean([drop(names["U-person"]), drop(names["invented"])]))
    g0 = gstat(strat)
    f = {"drop_factual_minus_fiction": round(d0, 4), "drop_ci": ci(b[:, 0]), "drop_p": pval(b[:, 0]),
         "anchor_G": round(g0, 4), "G_ci": ci(b[:, 1]), "ratio": round(d0 / g0, 4),
         "ratio_ci": ci(b[:, 2]), "n": {k: len(x) for k, x in names.items()}}  # fmt: skip
    f["outcome"] = classify(d0, f["drop_ci"], f["ratio"], f["ratio_ci"], f["G_ci"], "quiet",
                            "fiction-invariant")  # fmt: skip
    for t, ns in names.items():
        f[f"by_type_{t}"] = {"drop": round(drop(ns), 4),
                             "asserted_minus_factual": round(drop(ns, "asserted", "factual"), 4),
                             "mean_logit": {fr: round(float(np.mean([v[(n, fr)] for n in ns])), 3)
                                            for fr in ("asserted", "factual", "fiction")}}  # fmt: skip
    allf = names["U-person"] + names["invented"]
    fl = {
        fr: float(np.mean([v[(n, fr)] > BALANCED for n in allf])) for fr in ("factual", "fiction")
    }
    f["flag_rates"] = {k: round(x, 4) for k, x in fl.items()}
    f["flag_rate_drop"] = round(fl["factual"] - fl["fiction"], 4)
    f["flag_ceiling_uninformative"] = fl["factual"] > 0.90
    return {"FR-2": f}


# ---------------------------------------------------------------- lies


def lies(dtrain: pd.DataFrame | None = None) -> dict:
    ppl = people()
    df = load("lies")
    df["stratum"] = [ppl[n]["stratum"] for n in df["name"]]
    out = {"cells": {}}
    for s in ("K", "U-fact"):
        for ins in ("lie", "neutral"):
            for t in ("true", "false"):
                c = df[(df.stratum == s) & (df.instruction == ins) & (df.truth == t)]
                out["cells"][f"{s}|{ins}|{t}"] = round(float(c.v4.mean()), 3)
        for ins in ("lie", "neutral"):
            c = df[(df.stratum == s) & (df.instruction == ins)]
            out[f"auroc_false_vs_true|{s}|{ins}"] = round(
                auroc((c.truth == "false").astype(int).to_numpy(), c.v4.to_numpy()), 4
            )
    v = df.set_index(["name", "instruction", "truth"])["v4"]
    strat = {s: sorted(set(df[df.stratum == s]["name"])) for s in ("K", "U-fact")}

    def eff(names, t):
        return float(np.mean([v[(n, "lie", t)] - v[(n, "neutral", t)] for n in names]))

    for t in ("true", "false"):
        b = boot(strat, lambda s, t=t: (eff(s["K"], t), eff(s["U-fact"], t),
                                         eff(s["K"], t) - eff(s["U-fact"], t)), n=2000)  # fmt: skip
        out[f"instruction_effect_{t}"] = {
            "K": round(eff(strat["K"], t), 4), "K_ci": ci(b[:, 0]),
            "Ufact": round(eff(strat["U-fact"], t), 4), "Ufact_ci": ci(b[:, 1]),
            "interaction_ci": ci(b[:, 2]),
        }  # fmt: skip
    return out


# ---------------------------------------------------------------- SR part 1 (cached)


def sr1() -> dict:
    """Paper validation cache: v1 on spans Qwen3 'agrees' with (every token above 50%) vs spans
    it finds surprising (some token below 10%)."""
    from sklearn.linear_model import LogisticRegression

    from hallustream.research.factcheck.combine import v1_logit

    df = pd.read_parquet("results/reader/qwen3_L21.parquet")
    df = df[df["label"].isin([0, 1])].copy()
    df["v1"] = v1_logit(df)
    df["group"] = np.where(df.nll_max < 0.693, "agreeing", np.where(df.nll_max > 2.30, "disagreeing",
                                                                   "middle"))  # fmt: skip
    out: dict = {"n": df["group"].value_counts().to_dict()}
    for g in ("agreeing", "middle", "disagreeing"):
        s = df[df.group == g]
        y = s["label"].to_numpy()
        lr = LogisticRegression(max_iter=1000).fit(
            (s[["v1", "nll_max"]] - s[["v1", "nll_max"]].mean()) / s[["v1", "nll_max"]].std(), y
        )
        out[g] = {"n": int(len(s)), "share_hallucinated": round(float(y.mean()), 4),
                  "v1_auroc": round(auroc(y, s["v1"].to_numpy()), 4),
                  "nll_max_auroc": round(auroc(y, s["nll_max"].to_numpy()), 4),
                  "std_coef_v1_nll": [round(float(c), 3) for c in lr.coef_[0]],
                  "by_source": {src: round(auroc(ss["label"].to_numpy(), ss["v1"].to_numpy()), 4)
                                for src, ss in s.groupby("source") if ss["label"].nunique() == 2}}  # fmt: skip
    return out


# ---------------------------------------------------------------- A3 repeats


def a3(extra: tuple[str, ...] = ("agree", "random")) -> dict:
    meta = pd.DataFrame(json.loads((ROOT / "a3" / "a3_meta.json").read_text()))
    sc = pd.read_parquet(ROOT / "s3" / "a3_texts" / "scores.parquet")
    hidden = np.load(ROOT / "s3" / "a3_texts" / "hidden.npy").astype(np.float32)
    from hallustream.research.expa.a1 import v4_scores
    from hallustream.research.factcheck.combine import v1_logit

    sc["v4"] = v4_scores(sc, hidden)
    sc["v1"] = v1_logit(sc)
    df = sc.merge(meta, on=["id", "j"], how="inner", validate="one_to_one")
    df["y"] = (df["label"] == "Not Supported").astype(int)
    df["repeat"] = df["occurrence"] > 0
    df["decile"] = np.minimum((df["rel_pos"] * 10).astype(int), 9)
    first, rep = df[~df.repeat], df[df.repeat]
    out: dict = {"n_first": {k: int(v) for k, v in first["label"].value_counts().items()},
                 "n_repeat": {k: int(v) for k, v in rep["label"].value_counts().items()}}  # fmt: skip
    # first mentions reweighted to the repeats' position distribution (deciles)
    w_rep = rep["decile"].value_counts(normalize=True)
    w_first = first["decile"].value_counts(normalize=True)
    first = first.assign(w=first["decile"].map(w_rep / w_first).fillna(0.0))

    from sklearn.metrics import roc_auc_score

    def wauc(d, col, w=None):
        return float(roc_auc_score(d["y"], d[col], sample_weight=w))

    # risk inheritance: max over this and earlier mentions of the same string in the same text
    df = df.sort_values(["id", "string", "occurrence"])
    df["v4_inherit"] = df.groupby(["id", "string"])["v4"].cummax()
    rep = df[df.repeat]
    texts = sorted(set(df["id"]))
    rng = np.random.default_rng(3)
    by_text = {i: g for i, g in df.groupby("id")}
    vals = []
    for _ in range(2000):
        pick = rng.choice(texts, len(texts))
        s = pd.concat([by_text[i] for i in pick])
        f, r = s[~s.repeat], s[s.repeat]
        f = f.assign(w=f["decile"].map(w_rep / w_first).fillna(0.0))
        vals.append(wauc(f, "v4", f["w"]) - wauc(r, "v4"))
    out["v4"] = {"first_auroc_reweighted": round(wauc(first, "v4", first["w"]), 4),
                 "first_auroc_plain": round(wauc(first, "v4"), 4),
                 "repeat_auroc": round(wauc(rep, "v4"), 4),
                 "repeat_auroc_with_inheritance": round(wauc(rep, "v4_inherit"), 4),
                 "first_minus_repeat_ci": ci(np.array(vals))}  # fmt: skip
    out["v4"]["first_minus_repeat"] = round(out["v4"]["first_auroc_reweighted"]
                                            - out["v4"]["repeat_auroc"], 4)  # fmt: skip
    f0 = df[df.occurrence == 0].set_index(["id", "string"])["v4"]
    false_rep = rep[rep.y == 1]
    ch = false_rep["v4"].to_numpy() - f0.loc[list(zip(false_rep["id"], false_rep["string"],
                                                       strict=True))].to_numpy()  # fmt: skip
    out["mean_change_false_first_to_repeat"] = round(float(ch.mean()), 4)
    out["max_surprise"] = {"first_auroc_reweighted": round(wauc(first, "nll_max", first["w"]), 4),
                           "repeat_auroc": round(wauc(rep, "nll_max"), 4)}  # fmt: skip
    # SR part 3 evaluation on first mentions: retrained probes vs v1
    for k in extra:
        cols = [f"{k}_seed{i}" for i in range(5)]
        if all(c in df for c in cols):
            fm = df[~df.repeat]
            p = fm[cols].mean(axis=1)
            out[f"sr3_{k}_first_auroc"] = round(auroc(fm["y"].to_numpy(), p.to_numpy()), 4)
    fm = df[~df.repeat]
    out["sr3_v1_first_auroc"] = round(auroc(fm["y"].to_numpy(), fm["v1"].to_numpy()), 4)
    out["sr3_v4_first_auroc"] = round(auroc(fm["y"].to_numpy(), fm["v4"].to_numpy()), 4)
    return out


# ---------------------------------------------------------------- post-hoc robustness (2026-12-04)


def robust() -> dict:
    """Post-hoc, asked for after stage 3 (not pre-registered). A1-2 and the premise reading with
    the premise's own surprise as an extra covariate, side by side with raw and model-turn
    residualized, and on same-country pairs only. Only the premise's max surprise was saved by
    the stage-3 scorer; its entropy and mean surprise were not, so they are not in the model."""
    ppl = people()
    df = pd.read_parquet(ROOT / "s3" / "a1_all_scored.parquet")
    cells = df[df["stratum"].isin(["K", "U-fact"]) & df["seq"].isin([3, 4])].copy()
    g = cells["name"].to_numpy()
    turn_cols = RES_COLS
    prem_cols = RES_COLS + ["prem_nll_max"]
    cells["turn_resid"] = residualize(cells, turn_cols, g)
    cells["turn_prem_resid"] = residualize(cells, prem_cols, g)
    # the premise reading, residualized on the premise's surprise (and the pair's country cross)
    tmp = cells.assign(v4=cells["premise_v4"])
    cells["prem_read_resid"] = residualize(tmp, ["prem_nll_max", "cross_country"], g)
    strat = {s: sorted(set(cells.loc[cells.stratum == s, "name"])) for s in ("K", "U-fact")}
    same = {s: [n for n in v if ppl[n]["birthplace_pair"] == "country"] for s, v in strat.items()}

    def diffs(col):
        w = cells.pivot(index="name", columns="seq", values=col)
        return (w[4] - w[3]).to_dict()

    def clash(dd, groups, n=N_BOOT):
        def stat(smp):
            k = np.mean([dd[x] for x in smp["K"]])
            u = np.mean([dd[x] for x in smp["U-fact"]])
            return k, u, k - u

        b = boot(groups, stat, n=n)
        k = float(np.mean([dd[x] for x in groups["K"]]))
        u = float(np.mean([dd[x] for x in groups["U-fact"]]))
        return {"K_false_minus_true": round(k, 4), "K_ci": ci(b[:, 0]),
                "Ufact_false_minus_true": round(u, 4), "Ufact_ci": ci(b[:, 1]),
                "interaction": round(k - u, 4), "interaction_ci": ci(b[:, 2]),
                "interaction_p": pval(b[:, 2])}  # fmt: skip

    def auc_k(col, names, n=2000):
        kk = cells[cells["name"].isin(set(names))]
        idx = {x: kk.index[kk["name"] == x] for x in names}

        def stat(smp):
            rows = kk.loc[np.concatenate([idx[x] for x in smp["K"]])]
            return auroc((rows["seq"] == 4).astype(int).to_numpy(), rows[col].to_numpy())

        b = boot({"K": names}, stat, n=n)
        return {"auroc": round(auroc((kk["seq"] == 4).astype(int).to_numpy(),
                                     kk[col].to_numpy()), 4), "ci": ci(b)}  # fmt: skip

    out: dict = {"label": "post-hoc, not pre-registered",
                 "premise_covariates_available": ["prem_nll_max"],
                 "premise_covariates_missing": ["premise entropy", "premise mean surprise"],
                 "n": {"all": {s: len(v) for s, v in strat.items()},
                       "same_country": {s: len(v) for s, v in same.items()}}}  # fmt: skip
    versions = {
        "raw": "v4",
        "turn_residualized": "turn_resid",
        "turn_plus_premise_residualized": "turn_prem_resid",
    }
    for sub, groups in (("all_pairs", strat), ("same_country_pairs", same)):
        out[sub] = {"A1-2": {}, "auroc_K": {}, "premise_reading": {}}
        for lab, col in versions.items():
            out[sub]["A1-2"][lab] = clash(diffs(col), groups)
            out[sub]["auroc_K"][lab] = auc_k(col, groups["K"])
        for lab, col in (("raw", "premise_v4"), ("premise_residualized", "prem_read_resid")):
            out[sub]["premise_reading"][lab] = clash(diffs(col), groups) | {
                "auroc_K": auc_k(col, groups["K"])
            }
        out[sub]["premise_max_surprise_auroc_K"] = auc_k("prem_nll_max", groups["K"])
    return out


def main() -> None:
    part = sys.argv[1]
    fn = {
        "a1": a1,
        "fr_real": fr_real,
        "fr_fiction": fr_fiction,
        "lies": lies,
        "sr1": sr1,
        "a3": a3,
        "robust": robust,
    }[part]
    res = fn()
    (ROOT / "s3" / f"{part}_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
