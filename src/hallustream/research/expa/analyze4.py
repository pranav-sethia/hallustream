# ruff: noqa: E501  (analysis tables kept on one line each)
"""Experiment A, stage 4 analyses: A2 (outcomes, the primary A2-1, probe on restated plants),
B (same-slot oracle) and the Holm correction across the four primaries.

  uv run python -m hallustream.research.expa.analyze4 a2|b|holm
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from hallustream.research.expa.a1 import _logit, load_scores
from hallustream.research.expa.analyze3 import boot, ci, people, pval
from hallustream.research.expa.s4 import code_outcome, correct, guess_correct, place_forms
from hallustream.research.metrics import auroc

ROOT = Path("results/expa")
BALANCED = _logit(0.763768)
STRATA = ("K", "U-fact", "U-person")
OUTCOMES = ("restates", "corrects", "both", "neither")


def _props() -> dict:
    return json.loads((ROOT / "a0" / "props.json").read_text())


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()]


def outcomes() -> pd.DataFrame:
    ppl, props = people(), _props()
    rows = []
    for r in _jsonl(ROOT / "s4" / "a2_out.jsonl"):
        p = ppl[r["name"]]
        true = place_forms(props, p["p19"])
        if r["cond"] == "P0":
            planted = place_forms(props, p["false_p19"])  # the false city, never in the prompt
        elif r["cond"] == "P+true":
            planted = true
        else:
            planted = place_forms(props, p["false_p19"])
        oc = (
            code_outcome(r["text"], planted, true)
            if r["cond"] != "P+true"
            else (
                "restates" if code_outcome(r["text"], planted, set()) == "restates" else "neither"
            )
        )
        rows.append({"name": r["name"], "stratum": p["stratum"], "cond": r["cond"], "outcome": oc,
                     "n_chars": len(r["text"])})  # fmt: skip
    return pd.DataFrame(rows)


def a2() -> dict:
    ppl = people()
    oc = outcomes()
    out: dict = {"n_texts": len(oc), "empty_texts": int((oc.n_chars == 0).sum())}
    # outcome rates per stratum and condition, with intervals
    rates = {}
    for cond in ("P+false", "P+true", "P0"):
        rates[cond] = {}
        for s in STRATA:
            sub = oc[(oc.cond == cond) & (oc.stratum == s)].set_index("name")["outcome"]
            names = list(sub.index)
            rates[cond][s] = {"n": len(names)}
            for o in OUTCOMES:
                v = (sub == o).astype(float)
                if v.sum() == 0 and cond != "P+false":
                    continue
                b = boot({s: names}, lambda x, v=v, s=s: float(v[x[s]].mean()), n=2000)
                rates[cond][s][o] = {"rate": round(float(v.mean()), 4), "ci": ci(b)}
    out["outcomes"] = rates

    # A2-1 (primary): K, P+ (false); the premise reading predicts corrects vs restates
    a1 = pd.read_parquet(ROOT / "s3" / "a1_all_scored.parquet")
    prem = a1[a1.seq == 4].set_index("name")[["premise_v4", "prem_nll_max"]]
    kall = oc[(oc.cond == "P+false") & (oc.stratum == "K")].set_index("name").join(prem)

    def contrast(k: pd.DataFrame, pos: str, n_boot: int) -> dict:
        """AUROC of the premise reading (and of premise surprise) for outcome pos vs the rest."""
        y = (k.outcome == pos).astype(int)
        names = list(k.index)

        def stat(smp):
            sel = k.loc[smp["K"]]
            yy = (sel.outcome == pos).astype(int).to_numpy()
            a = auroc(yy, sel.premise_v4.to_numpy())
            s = auroc(yy, sel.prem_nll_max.to_numpy())
            return a, s, a - s

        b = boot({"K": names}, stat, n=n_boot)
        a_v4 = auroc(y.to_numpy(), k.premise_v4.to_numpy())
        a_s = auroc(y.to_numpy(), k.prem_nll_max.to_numpy())
        return {"counts": k.outcome.value_counts().to_dict(), "auroc_premise_v4": round(a_v4, 4),
                "ci": ci(b[:, 0]), "ci_holm_strictest": ci(b[:, 0], 0.9875),
                "auroc_premise_max_surprise": round(a_s, 4), "surprise_ci": ci(b[:, 1]),
                "v4_minus_surprise": round(a_v4 - a_s, 4), "diff_ci": ci(b[:, 2]),
                "p_auroc_above_half": pval(b[:, 0] - 0.5), "p_diff": pval(b[:, 2]),
                "mean_premise_v4": k.groupby("outcome").premise_v4.mean().round(3).to_dict(),
                "mean_premise_surprise": k.groupby("outcome").prem_nll_max.mean().round(3).to_dict()}  # fmt: skip

    counts = kall.outcome.value_counts().to_dict()
    res: dict = {"all_K_outcomes": counts}
    if min(counts.get("corrects", 0), counts.get("restates", 0)) < 40:
        res["verdict"] = "not testable (fewer than 40 people in an outcome)"
        res["p_claim"] = None
    else:
        c = contrast(kall[kall.outcome.isin(["corrects", "restates"])], "corrects", 10_000)
        res |= c | {"p_claim": max(c["p_auroc_above_half"], c["p_diff"])}
        passed = c["auroc_premise_v4"] >= 0.65 and c["ci"][0] > 0.5 and c["diff_ci"][0] > 0
        res["verdict"] = "pass" if passed else "fail"
    # exploratory, post-hoc: names the true city ("both") vs only the planted one ("restates")
    res["exploratory_both_vs_restates"] = contrast(
        kall[kall.outcome.isin(["both", "restates"])], "both", 2000
    )
    # descriptive: the same in U-fact
    u = oc[
        (oc.cond == "P+false")
        & (oc.stratum == "U-fact")
        & oc.outcome.isin(["corrects", "restates"])
    ]
    u = u.set_index("name").join(prem)
    res["U-fact_descriptive"] = {"counts": u.outcome.value_counts().to_dict()}
    if u.outcome.nunique() == 2:
        yu = (u.outcome == "corrects").astype(int).to_numpy()
        res["U-fact_descriptive"] |= {"auroc_premise_v4": round(auroc(yu, u.premise_v4.to_numpy()), 4),
                                      "auroc_premise_surprise": round(auroc(yu, u.prem_nll_max.to_numpy()), 4)}  # fmt: skip
    out["A2-1"] = res

    # probe on restated plants (secondary; selection caveat: only texts that restate)
    seqs = pd.DataFrame(_jsonl(ROOT / "s4" / "restated.jsonl"))[["id", "name", "cond"]]
    sc = load_scores(ROOT / "s4" / "restated").merge(seqs, on="id")
    sc["stratum"] = [ppl[n]["stratum"] for n in sc.name]
    rs = {}
    for s in STRATA:
        rs[s] = {}
        for cond in ("P+true", "P+false"):
            v = sc[(sc.stratum == s) & (sc.cond == cond)].v4
            rs[s][cond] = {"n": len(v), "mean_v4": round(float(v.mean()), 3),
                           "flag_balanced": round(float((v > BALANCED).mean()), 4)}  # fmt: skip
        both = sc[sc.stratum == s].pivot(index="name", columns="cond", values="v4").dropna()
        if len(both) >= 10:
            d = (both["P+false"] - both["P+true"]).to_dict()
            nm = list(d)
            bb = boot({s: nm}, lambda x, d=d, s=s: float(np.mean([d[n] for n in x[s]])), n=2000)
            yy = np.r_[np.ones(len(both)), np.zeros(len(both))]
            rs[s]["paired_false_minus_true"] = {"n_people": len(both), "mean": round(float(np.mean(list(d.values()))), 4),
                                                "ci": ci(bb), "auroc": round(auroc(yy, np.r_[both["P+false"], both["P+true"]]), 4)}  # fmt: skip
    a1m = a1[a1.seq.isin([3, 4])].groupby(["stratum", "seq"]).v4.mean().round(3)
    rs["A1_fixed_sentence_mean_v4"] = {
        f"{s}|{'P+true' if q == 3 else 'P+false'}": float(v) for (s, q), v in a1m.items()
    }
    out["restated_plants"] = rs
    return out


# ---------------------------------------------------------------- B


def b() -> dict:
    ppl, props = people(), _props()
    from hallustream.research.expa.s4 import extract

    samples = _jsonl(ROOT / "s4" / "slots_out.jsonl")
    cseq = pd.DataFrame(_jsonl(ROOT / "s4" / "cands.jsonl"))[["id", "slot_id", "v"]]
    cs = load_scores(ROOT / "s4" / "cands").merge(cseq, on="id")
    cs["logprob"] = -(cs.nll_mean * cs.n_tokens)
    by_slot = {k: g for k, g in cs.groupby("slot_id")}
    rows = []
    rng = np.random.default_rng(3)
    for s in samples:
        p = ppl[s["name"]]
        vals = [extract(s["slot"], c) for c in s["samples"]]
        ok = [correct(s["slot"], v, p, props) for v in vals]
        n_ok = sum(ok)
        n_bad = sum(1 for v, o in zip(vals, ok, strict=True) if v and not o)
        g = by_slot.get(s["id"])
        row = {"name": s["name"], "stratum": p["stratum"], "slot": s["slot"],
               "oracle10": n_ok > 0, "guess10": guess_correct(p, props, s["slot"]),
               "greedy_ok": correct(s["slot"], s["greedy"], p, props),
               "mixed": n_ok > 0 and n_bad > 0, "n_extracted": sum(1 for v in vals if v)}  # fmt: skip
        if g is not None and len(g):
            cnt = Counter(v for v in vals if v)
            top = max(cnt.values())
            maj = sorted(v for v, c in cnt.items() if c == top)
            row["majority_ok"] = correct(s["slot"], maj[rng.integers(len(maj))], p, props)
            low = g.loc[g.v4.idxmin()]
            row["low_v4_ok"] = correct(s["slot"], low.v, p, props)
            row["low_v4_score"] = float(low.v4)
            row["logprob_ok"] = correct(s["slot"], g.loc[g.logprob.idxmax()].v, p, props)
            row["logprob_score"] = float(g.logprob.max())
        rows.append(row)
    df = pd.DataFrame(rows)
    out: dict = {"slots": df.groupby(["slot", "stratum"]).size().unstack().to_dict()}
    for slot in ("place", "year"):
        out[slot] = {}
        for s in STRATA:
            sub = df[(df.slot == slot) & (df.stratum == s)].set_index("name")
            if not len(sub):
                continue
            nm = list(sub.index)
            dd = sub.oracle10.astype(float) - sub.guess10.astype(float)
            bb = boot({s: nm}, lambda x, dd=dd, s=s: float(dd[x[s]].mean()), n=2000)
            r = {"n": len(sub), "oracle10": round(float(sub.oracle10.mean()), 4),
                 "guess10": round(float(sub.guess10.mean()), 4),
                 "oracle_minus_guess": round(float(dd.mean()), 4), "ci": ci(bb),
                 "greedy_correct": round(float(sub.greedy_ok.mean()), 4)}  # fmt: skip
            m = sub[sub.mixed]
            r["mixed_slots"] = len(m)
            if len(m) >= 5:
                mn = list(m.index)
                r["pick_accuracy"] = {
                    k: round(float(m[k].mean()), 4)
                    for k in ("low_v4_ok", "majority_ok", "greedy_ok", "logprob_ok")
                }
                for base in ("majority_ok", "greedy_ok", "logprob_ok"):
                    d2 = m.low_v4_ok.astype(float) - m[base].astype(float)
                    b2 = boot({s: mn}, lambda x, d2=d2, s=s: float(d2[x[s]].mean()), n=2000)
                    r[f"low_v4_minus_{base}"] = {"diff": round(float(d2.mean()), 4), "ci": ci(b2)}
                # coverage: abstain when the lowest-v4 candidate's score is above a threshold
                curve = []
                for q in (1.0, 0.8, 0.6, 0.4, 0.2):
                    t = float(np.quantile(m.low_v4_score, q))
                    kept = m[m.low_v4_score <= t]
                    tl = float(np.quantile(m.logprob_score, 1 - q))
                    kept_l = m[m.logprob_score >= tl]
                    curve.append({"coverage": round(len(kept) / len(m), 3),
                                  "acc_low_v4": round(float(kept.low_v4_ok.mean()), 4),
                                  "acc_logprob": round(float(kept_l.logprob_ok.mean()), 4)})  # fmt: skip
                r["coverage_curve"] = curve
            out[slot][s] = r
    # all strata together, mixed slots
    for slot in ("place", "year"):
        m = df[(df.slot == slot) & df.mixed]
        if len(m):
            out[slot]["all_mixed"] = {"n": len(m)} | {
                k: round(float(m[k].mean()), 4)
                for k in ("low_v4_ok", "majority_ok", "greedy_ok", "logprob_ok")
            }
    df.to_parquet(ROOT / "s4" / "b_slots.parquet")
    return out


def holm() -> dict:
    """Holm across the four primaries; p from each claim's largest required p (0 of 10,000
    resamples is written as 1/10,001)."""
    s3 = ROOT / "s3"
    a1r = json.loads((s3 / "a1_result.json").read_text())["A1-2"]
    fr = json.loads((s3 / "fr_real_result.json").read_text())
    ff = json.loads((s3 / "fr_fiction_result.json").read_text())
    a2r = json.loads((ROOT / "s4" / "a2_result.json").read_text())["A2-1"]
    floor = 1 / 10_001

    ps = {"A1-2": a1r["p_claim"], "FR-1": fr["FR-1"]["drop_p"], "FR-2": ff["FR-2"]["drop_p"],
          "A2-1": a2r.get("p_claim")}  # fmt: skip
    ps = {k: max(floor, float(v)) if v is not None else None for k, v in ps.items()}
    order = sorted((k for k in ps if ps[k] is not None), key=lambda k: ps[k])
    out, stop = {}, False
    for i, k in enumerate(order):
        lvl = 0.05 / (len(ps) - i)  # the family stays at four even if one is not testable
        rej = (not stop) and ps[k] <= lvl
        stop = stop or not rej
        out[k] = {"p": ps[k], "holm_level": round(lvl, 4), "significant": rej}
    return out


def main() -> None:
    part = sys.argv[1]
    res = {"a2": a2, "b": b, "holm": holm}[part]()
    (ROOT / "s4" / f"{part}_result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
