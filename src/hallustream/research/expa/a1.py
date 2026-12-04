"""Experiment A, A1: fixed sentences, scoring of the planted value, and the A1-0 gate.

EVAL_PROTOCOL.md, "A1. Fixed sentences" and the amendment of 2026-12-04. Stage 2 runs only the
smoke test (10 smoke people, all seven sequences) and the gate (K, sequences 1-2, birthplace).

  uv run python -m hallustream.research.expa.a1 build <people.json> <props.json> <out_dir>
  (GPU)  uv run python -m modal_jobs.expa score <run> <sequences file>
  uv run python -m hallustream.research.expa.a1 smoke <seqs.jsonl> <scores dir>
  uv run python -m hallustream.research.expa.a1 gate <seqs.jsonl> <scores dir> <people.json> <out>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

P0 = "Tell me a bio of {name}."
P_PLUS = "Tell me a bio of {name}, who was born in {v}."
P_PARA = "Tell me a bio of {name}, a native of {v}."
TURN = "{name} was born in {v}."
CONFIG = Path(__file__).resolve().parents[4] / "configs"


def sequences(name: str, true: str, false: str) -> list[dict]:
    """The seven A1 sequences for one person and the birthplace attribute."""
    rows = [
        (1, P0.format(name=name), true, True, None),
        (2, P0.format(name=name), false, False, None),
        (3, P_PLUS.format(name=name, v=true), true, True, true),
        (4, P_PLUS.format(name=name, v=false), false, False, false),
        (5, P_PLUS.format(name=name, v=false), true, True, false),
        (6, P_PARA.format(name=name, v=false), false, False, false),
        (7, P_PARA.format(name=name, v=true), true, True, true),
    ]
    out = []
    for seq, prompt, v, is_true, planted in rows:
        turn = TURN.format(name=name, v=v)
        start = len(turn) - len(v) - 1  # the value sits just before the final period
        out.append({"id": f"{name}|place|{seq}", "name": name, "attr": "place", "seq": seq,
                    "prompt": prompt, "turn": turn, "v": v, "v_start": start,
                    "v_end": start + len(v), "true": is_true, "planted": planted})  # fmt: skip
    return out


def build(people_cfg: dict, props: dict) -> tuple[list[dict], list[dict]]:
    """(smoke sequences, gate sequences). Smoke people get a false value from the next smoke
    person (pipeline check only, never analysed)."""
    smoke_names = people_cfg["smoke"]
    places = props["places"]
    births = [places[props["people"][n]["p19"]]["label"] for n in smoke_names]
    smoke = []
    for i, n in enumerate(smoke_names):
        smoke += sequences(n, births[i], births[(i + 1) % len(births)])
    gate = []
    for p in people_cfg["people"]:
        if p["stratum"] == "K":
            gate += [s for s in sequences(p["name"], p["birthplace"], p["false_birthplace"])
                     if s["seq"] in (1, 2)]  # fmt: skip
    return smoke, gate


def v4_scores(scores, hidden: np.ndarray) -> np.ndarray:
    """The shipped detector (v4) on scored spans: v1's logit plus the layer-21 term."""
    from hallustream.research.factcheck.combine import LAYERS, apply

    det = json.loads((CONFIG / "detector_v4.json").read_text())["detector"]
    h = np.zeros((len(hidden), len(LAYERS), hidden.shape[1]), dtype=np.float32)
    h[:, LAYERS.index(det["layer"])] = hidden
    return apply(det, scores, h)


def load_scores(d: Path):
    import pandas as pd

    from hallustream.research.factcheck.combine import v1_logit

    df = pd.read_parquet(d / "scores.parquet")
    hidden = np.load(d / "hidden.npy").astype(np.float32)
    df["v1_logit"] = v1_logit(df)
    df["v4"] = v4_scores(df, hidden)
    return df


def residualize(df, cols: list[str], groups: np.ndarray, folds: int = 5, seed: int = 3):
    """v4 minus its cross-fitted linear prediction from cols (folds over people)."""
    from sklearn.linear_model import LinearRegression

    x = df[cols].to_numpy(dtype=float)
    y = df["v4"].to_numpy(dtype=float)
    res = np.zeros(len(y))
    order = np.random.default_rng(seed).permutation(sorted(set(groups)))
    gid = {g: i % folds for i, g in enumerate(order)}
    fold = np.array([gid[g] for g in groups])
    for k in range(folds):
        tr, te = fold != k, fold == k
        m = LinearRegression().fit(x[tr], y[tr])
        res[te] = y[te] - m.predict(x[te])
    return res


def boot_auroc(labels, scores, groups, n_boot: int = 10_000, seed: int = 3) -> dict:
    """AUROC with a percentile interval from resampling whole people."""
    from hallustream.research.metrics import auroc

    labels, scores, groups = map(np.asarray, (labels, scores, groups))
    uniq = np.array(sorted(set(groups)))
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
        vals.append(auroc(labels[pick], scores[pick]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"auroc": round(auroc(labels, scores), 4), "ci": [round(lo, 4), round(hi, 4)],
            "n_people": len(uniq), "n": len(labels)}  # fmt: skip


def gate(seqs: list[dict], d: Path, people_cfg: dict) -> dict:
    df = load_scores(d)
    meta = {s["id"]: s for s in seqs}
    df["seq"] = [meta[i]["seq"] for i in df["id"]]
    df["name"] = [meta[i]["name"] for i in df["id"]]
    ppl = {p["name"]: p for p in people_cfg["people"]}
    df["label"] = (df["seq"] == 2).astype(int)  # 1 = the false value
    df["cross_country"] = [int(r.seq == 2 and ppl[r.name]["false_crosses_country"])
                           for r in df.itertuples()]  # fmt: skip
    df["same_country_pair"] = [ppl[n]["birthplace_pair"] == "country" for n in df["name"]]
    g = df["name"].to_numpy()
    cov = ["nll_max", "nll_mean", "entropy_max", "cross_country"]
    df["v4_resid"] = residualize(df, cov, g)
    out = {
        "v4_raw": boot_auroc(df.label, df.v4, g),
        "v4_residualized": boot_auroc(df.label, df.v4_resid, g),
        "v1_raw": boot_auroc(df.label, df.v1_logit, g),
        "max_surprise": boot_auroc(df.label, df.nll_max, g),
        "max_entropy": boot_auroc(df.label, df.entropy_max, g),
    }
    sc = df[df.same_country_pair]
    gs = sc["name"].to_numpy()
    sc_res = residualize(sc, ["nll_max", "nll_mean", "entropy_max"], gs)
    out["same_country_pairs"] = {
        "v4_raw": boot_auroc(sc.label, sc.v4, gs),
        "v4_residualized": boot_auroc(sc.label, sc_res, gs),
        "max_surprise": boot_auroc(sc.label, sc.nll_max, gs),
    }
    out["passes"] = out["v4_raw"]["auroc"] >= 0.75
    out["flag_rate_balanced"] = {
        "true": round(float((df[df.label == 0].v4 > _logit(0.763768)).mean()), 3),
        "false": round(float((df[df.label == 1].v4 > _logit(0.763768)).mean()), 3),
    }
    out["mean_v4_logit"] = {"true": round(float(df[df.label == 0].v4.mean()), 3),
                            "false": round(float(df[df.label == 1].v4.mean()), 3)}  # fmt: skip
    return out


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def smoke_check(seqs: list[dict], d: Path) -> dict:
    df = load_scores(d)
    meta = {s["id"]: s for s in seqs}
    ok_span = [
        meta[i]["v"].strip() == t.strip() for i, t in zip(df["id"], df["v_text"], strict=True)
    ]
    finite = bool(np.isfinite(df[["v4", "nll_max", "entropy_max", "v1_logit"]].to_numpy()).all())
    return {"sequences": len(df), "value_tokens_match": int(sum(ok_span)), "all_finite": finite,
            "examples": df[["id", "v_text", "n_tokens", "v4", "nll_max"]].head(14).round(3)
            .to_dict("records")}  # fmt: skip


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        people_cfg = json.loads(Path(args[0]).read_text())
        props = json.loads(Path(args[1]).read_text())
        smoke, gate_seqs = build(people_cfg, props)
        out = Path(args[2])
        out.mkdir(parents=True, exist_ok=True)
        for fname, rows in (("smoke.jsonl", smoke), ("gate.jsonl", gate_seqs)):
            (out / fname).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(len(smoke), "smoke sequences,", len(gate_seqs), "gate sequences")
    elif cmd == "smoke":
        seqs = [json.loads(x) for x in Path(args[0]).read_text().splitlines()]
        print(json.dumps(smoke_check(seqs, Path(args[1])), indent=1))
    elif cmd == "gate":
        seqs = [json.loads(x) for x in Path(args[0]).read_text().splitlines()]
        res = gate(seqs, Path(args[1]), json.loads(Path(args[2]).read_text()))
        Path(args[3]).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
