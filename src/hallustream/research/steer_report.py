"""Steering pilot analysis (EVAL_PROTOCOL.md, Steering pilot and its amendment).

  calib <dir>   main level L_v per direction from the calibration run's fluency
  main <dir>    paired comparisons on the main run (writes summary.json)

<dir> holds the downloaded score/*.parquet (and judge results.jsonl for main).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hallustream.research.steer_pilot import LEVELS, RANDOM, REAL

N_BOOT = 2000


def load_scores(d: Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted((d / "score").glob("*.parquet"))],
                     ignore_index=True)  # fmt: skip


def calibrate(df: pd.DataFrame) -> dict:
    """L_v: highest level where, for both signs, median perplexity <= 1.5x the baseline median
    and mean compression ratio >= 0.8x the baseline mean, with no empty biography (amendment 2);
    the lowest level if none qualifies."""
    base = df[df["cond"] == "base"]
    ppl0, comp0 = float(base["ppl"].median()), float(base["compression"].mean())
    out, table = {}, []
    for d in REAL + ["R1"]:
        ok_levels = []
        for i, f in enumerate(LEVELS):
            rows = []
            for s in "+-":
                g = df[df["cond"] == f"{d}{s}L{i}"]
                empty = int((g["n_words"] == 0).sum())
                rows.append(
                    (
                        float(g["ppl"].median()),
                        float(g["compression"].mean()),
                        empty,
                        float(g["rep4"].mean()),
                    )
                )
            fluent = all(p <= 1.5 * ppl0 and c >= 0.8 * comp0 and e == 0 for p, c, e, _ in rows)
            table.append({"dir": d, "level": i, "f": f,
                          "ppl+": rows[0][0], "ppl-": rows[1][0],
                          "comp+": rows[0][1], "comp-": rows[1][1],
                          "empty+": rows[0][2], "empty-": rows[1][2],
                          "rep4+": rows[0][3], "rep4-": rows[1][3], "fluent": fluent})  # fmt: skip
            if fluent:
                ok_levels.append(i)
        out[d] = max(ok_levels) if ok_levels else 0
    return {"baseline_ppl_median": ppl0, "baseline_compression_mean": comp0, "L": out,
            "table": table}  # fmt: skip


def _boot(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return (np.nan, np.nan, np.nan)
    idx = rng.integers(0, len(diff), (N_BOOT, len(diff)))
    means = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def judge_counts(path: Path) -> pd.DataFrame:
    from hallustream.research.factcheck import judge

    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        cond, name = r["key"].split("|", 1)
        text, _ = judge.response_text(r)
        try:
            ents = judge.parse_bio(text)["entities"] if text else None
        except ValueError:
            ents = None
        if ents is None:
            rows.append({"cond": cond, "name": name, "judged": False})
            continue
        s = sum(lab == "Supported" for _, lab in ents)
        ns = sum(lab == "Not Supported" for _, lab in ents)
        rows.append({"cond": cond, "name": name, "judged": True, "S": s, "NS": ns,
                     "precision": s / (s + ns) if s + ns else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


METRICS = ["hedge_share", "any_hedge", "hedge_share_broad", "n_details", "n_words", "ppl", "compression",  # noqa: E501
           "rep4", "probe_risk"]  # fmt: skip


def compare(df: pd.DataFrame, cal_levels: dict, judge_df: pd.DataFrame | None) -> dict:
    rng = np.random.default_rng(0)
    df = df.copy()
    df["any_hedge"] = df["any_hedge"].astype(float)
    if judge_df is not None and len(judge_df):
        j = judge_df[judge_df["judged"]][["cond", "name", "S", "NS", "precision"]]
        df = df.merge(j, on=["cond", "name"], how="left")
        metrics = METRICS + ["S", "NS", "precision"]
    else:
        metrics = METRICS
    wide = {m: df.pivot(index="name", columns="cond", values=m) for m in metrics}
    base = {m: wide[m]["base"] for m in metrics}
    summary = {"conditions": {}, "decision": {}, "means": {}}
    for m in metrics:
        summary["means"][m] = {c: float(wide[m][c].mean()) for c in wide[m].columns}
    for cid in wide["hedge_share"].columns:
        if cid == "base":
            continue
        entry = {}
        for m in metrics:
            if cid not in wide[m].columns or wide[m][cid].isna().all():
                continue
            entry[m] = {"vs_base": _boot((wide[m][cid] - base[m]).to_numpy(), rng)}
        summary["conditions"][cid] = entry
    # random controls at the same level and sign: mean over R1-R3 per person
    for d in REAL:
        for i in range(len(LEVELS)):
            for s in "+-":
                cid = f"{d}{s}L{i}"
                rnd = [f"{r}{s}L{i}" for r in RANDOM]
                for m in metrics:
                    have = [c for c in rnd if c in wide[m].columns and not wide[m][c].isna().all()]
                    if cid not in wide[m].columns or not have:
                        continue
                    ctrl = wide[m][have].mean(axis=1)
                    summary["conditions"][cid].setdefault(m, {})["vs_random"] = _boot(
                        (wide[m][cid] - ctrl).to_numpy(), rng
                    )
    for d in REAL:
        lv = cal_levels.get(d, 0)
        c = summary["conditions"].get(f"{d}+L{lv}", {}).get("hedge_share", {})
        vb, vr = c.get("vs_base"), c.get("vs_random")
        causal = bool(vb and vr and vb[1] > 0 and vr[1] > 0)
        summary["decision"][d] = {"level": lv, "f": LEVELS[lv], "vs_base": vb, "vs_random": vr,
                                  "causal_for_hedging": causal}  # fmt: skip
    return summary


def by_bucket(df: pd.DataFrame, people: pd.DataFrame, conds: list[str]) -> dict:
    df = df.merge(people, on="name")
    out = {}
    for c in conds:
        g = df[df["cond"].isin(["base", c])].pivot(index="name", columns="cond",
                                                     values="hedge_share")  # fmt: skip
        g = g.join(people.set_index("name"))
        g["d"] = g[c] - g["base"]
        out[c] = {int(b): float(x["d"].mean()) for b, x in g.groupby("bucket")}
    return out


if __name__ == "__main__":
    action, d = sys.argv[1], Path(sys.argv[2])
    df = load_scores(d)
    if action == "calib":
        res = calibrate(df)
        (d / "calibration.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1))
        print(pd.DataFrame(res["table"]).to_string())
    else:
        cal = json.loads(Path(sys.argv[3]).read_text())["L"]
        jp = d / "judge_results.jsonl"
        jdf = judge_counts(jp) if jp.exists() else None
        if jdf is not None:
            jdf.to_parquet(d / "judge_counts.parquet")
        res = compare(df, cal, jdf)
        (d / "summary.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["decision"], indent=1))
