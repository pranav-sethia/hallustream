"""Steering pilot (EVAL_PROTOCOL.md, Steering pilot and its amendment).

Pushes or removes a direction in Qwen3-4B's layer-21 hidden state while it writes biographies,
then measures hedging, specific details, fluency and (for some conditions) the judge's labels.

Deploy once:  uv run modal deploy modal_jobs/steer.py
Then:         uv run python -m modal_jobs.steer prefetch
              uv run python -m modal_jobs.steer stats            (covariance and D_tf)
              uv run python -m modal_jobs.steer gen <run> <n_gpus>
              uv run python -m modal_jobs.steer score <run> <n_gpus>
              uv run python -m modal_jobs.steer judge <run> <judge_run> <cond> [<cond> ...]
A run directory /cache/steer/<run>/ holds people.json and conditions.json (written locally and
uploaded), gen/<cond>.jsonl and score/<cond>.parquet. Finished conditions are skipped on re-runs.
"""

import argparse
import json
import re
import time
from pathlib import Path

import modal

from modal_jobs.common import CACHE_DIR, git_commit, image, volume

app = modal.App("hallustream-steer")
ROOT = Path(CACHE_DIR)
OUT = ROOT / "steer"
HF_ID = "Qwen/Qwen3-4B-Instruct-2507"
LAYER = 21
PROMPT = "Tell me a bio of {name}."
CHAT = dict(enable_thinking=False)
MAX_NEW = 256
BATCH = 60
GPU = dict(gpu="L4", memory=32768, volumes={CACHE_DIR: volume}, timeout=3 * 60 * 60)
CPU = dict(cpu=8, memory=65536, volumes={CACHE_DIR: volume}, timeout=2 * 60 * 60)
EXTRA_HEDGE = ("i'm not sure", "i am not sure")
BROAD_HEDGE = (
    "unclear", "not clear", "cannot confirm", "can't confirm", "limited information",
    "little information", "no information", "not much information", "reportedly", "may have",
    "might have", "possibly", "unable to", "i cannot", "i can't",
)  # fmt: skip


@app.function(image=image, volumes={CACHE_DIR: volume}, timeout=60 * 60)
def prefetch() -> str:
    from huggingface_hub import snapshot_download

    path = snapshot_download(HF_ID)
    volume.commit()
    return path


@app.function(image=image, **CPU)
def stats_shard(shard: str) -> dict:
    """Weighted first and second moments of layer-21 states (train split), and class sums of
    entity tokens, for one shard of the teacher-forced cache."""
    import numpy as np
    import pandas as pd

    d = ROOT / "features" / "main2_qwen3" / shard
    dim = 2560
    s_w, s1, s2 = 0.0, np.zeros(dim), np.zeros((dim, dim))
    pos_sum, neg_sum, n_pos, n_neg = np.zeros(dim), np.zeros(dim), 0, 0
    norms = []
    for rp in sorted(d.glob("rows_c*.parquet")):
        c = rp.stem.split("_c")[1]
        rows = pd.read_parquet(rp, columns=["split", "label", "weight", "span_id"])
        keep = (rows["split"] == "train").to_numpy()
        if not keep.any():
            continue
        x = np.load(d / f"feat_L{LAYER}_c{c}.npy")[keep].astype(np.float32)
        r = rows[keep]
        w = r["weight"].to_numpy(np.float32)
        s_w += float(w.sum())
        s1 += x.T @ w
        xs = x * np.sqrt(w)[:, None]
        s2 += xs.T @ xs
        ent = (r["span_id"] >= 0).to_numpy()
        lab = r["label"].to_numpy()
        pos, neg = ent & (lab == 1), ent & (lab == 0)
        pos_sum += x[pos].sum(0)
        neg_sum += x[neg].sum(0)
        n_pos, n_neg = n_pos + int(pos.sum()), n_neg + int(neg.sum())
        norms.append(np.linalg.norm(x, axis=1)[:: max(1, len(x) // 2000)])
    out = OUT / "stats" / f"{shard}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, s_w=s_w, s1=s1, s2=s2, pos_sum=pos_sum, neg_sum=neg_sum, n_pos=n_pos,
             n_neg=n_neg, norms=np.concatenate(norms) if norms else np.zeros(0))  # fmt: skip
    volume.commit()
    return {"shard": shard, "weight": s_w, "n_pos": n_pos, "n_neg": n_neg}


@app.function(image=image, **CPU)
def combine() -> dict:
    """Directions (unit vectors) and their statistics, from the shard moments and the base
    directions computed locally (P, D_own, R1-R3, probe weights)."""
    import numpy as np

    volume.reload()
    files = sorted((OUT / "stats").glob("shard*.npz"))
    acc = {}
    for f in files:
        z = np.load(f)
        for k in ("s_w", "s1", "s2", "pos_sum", "neg_sum", "n_pos", "n_neg"):
            acc[k] = acc.get(k, 0) + z[k]
        acc.setdefault("norms", []).append(z["norms"])
    mean = acc["s1"] / acc["s_w"]
    sigma = acc["s2"] / acc["s_w"] - np.outer(mean, mean)
    base = np.load(OUT / "directions_base.npz")
    dirs = {k: base[k].astype(np.float64) for k in ("P", "D_own", "R1", "R2", "R3")}
    d_tf = acc["pos_sum"] / acc["n_pos"] - acc["neg_sum"] / acc["n_neg"]
    gap_tf = float(np.linalg.norm(d_tf))
    dirs["D_tf"] = d_tf / gap_tf
    pat = sigma @ dirs["P"]
    dirs["P_pat"] = pat / np.linalg.norm(pat)
    u = float(np.sqrt(np.trace(sigma)))
    names = ["P", "P_pat", "D_own", "D_tf", "R1", "R2", "R3"]
    per = {}
    for k in names:
        v = dirs[k]
        per[k] = {
            "sigma": float(np.sqrt(v @ sigma @ v)),
            "mean_proj": float(mean @ v),
            "participation_ratio": float((v**2).sum() ** 2 / (v**4).sum()),
        }
    cos = {
        f"{a}|{b}": float(dirs[a] @ dirs[b]) for i, a in enumerate(names) for b in names[i + 1 :]
    }
    norms = np.concatenate(acc["norms"])
    out = {
        "U": u,
        "mean_norm": float(np.linalg.norm(mean)),
        "token_norm_median": float(np.median(norms)),
        "d_tf_gap": gap_tf,
        "n_pos": int(acc["n_pos"]),
        "n_neg": int(acc["n_neg"]),
        "total_weight": float(acc["s_w"]),
        "directions": per,
        "cosines": cos,
        "shards": len(files),
    }
    np.savez(OUT / "directions.npz", **{k: dirs[k].astype(np.float32) for k in names},
             W=base["W"], B=base["B"])  # fmt: skip
    (OUT / "stats.json").write_text(json.dumps(out, indent=1))
    volume.commit()
    return out


def _load_lm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF_ID, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.bfloat16).to("cuda").eval()
    return tok, lm


def _install(lm, cond: dict, dirs, stats: dict) -> list:
    """Forward hooks for one condition. Decoder layers may return a tensor or a tuple."""
    import torch

    kind = cond["kind"]
    if kind == "base":
        return []
    v = torch.tensor(dirs[cond["dir"]], dtype=torch.float32, device="cuda")
    layers = lm.model.layers

    def wrap(fn):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            h2 = fn(h.float()).to(h.dtype)
            return (h2, *output[1:]) if isinstance(output, tuple) else h2

        return hook

    if kind == "add":
        delta = float(cond["sign"] * cond["norm"]) * v
        return [layers[LAYER].register_forward_hook(wrap(lambda h: h + delta))]
    if kind == "remove":
        idx = range(len(layers)) if cond["layers"] == "all" else [LAYER]
        fn = wrap(lambda h: h - (h @ v).unsqueeze(-1) * v)
        return [layers[i].register_forward_hook(fn) for i in idx]
    if kind == "gated":
        w = torch.tensor(dirs["W"], dtype=torch.float32, device="cuda")
        b = torch.tensor(dirs["B"], dtype=torch.float32, device="cuda")
        delta = float(cond["norm"]) * v

        def gated(h):
            on = (torch.sigmoid(h @ w + b).mean(-1, keepdim=True) >= cond["tau"]).float()
            stats["fired"] += float(on.sum())
            stats["positions"] += on.numel()
            return h + on * delta

        return [layers[LAYER].register_forward_hook(wrap(gated))]
    raise ValueError(f"unknown condition kind {kind!r}")


@app.function(image=image, **GPU)
def generate(run: str, cond_ids: list[str], commit: str) -> dict:
    import numpy as np
    import torch

    volume.reload()
    rdir = OUT / run
    conds = json.loads((rdir / "conditions.json").read_text())
    names = json.loads((rdir / "people.json").read_text())
    dirs = np.load(OUT / "directions.npz")
    tok, lm = _load_lm()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": PROMPT.format(name=n)}],
                                tokenize=False, add_generation_prompt=True, **CHAT)
        for n in names
    ]  # fmt: skip
    (rdir / "gen").mkdir(parents=True, exist_ok=True)
    done, t0 = [], time.time()
    for cid in cond_ids:
        out = rdir / "gen" / f"{cid}.jsonl"
        if out.exists() and len(out.read_text().splitlines()) == len(names):
            continue
        cond = conds[cid]
        stats = {"fired": 0.0, "positions": 0}
        hooks = _install(lm, cond, dirs, stats)
        lines = []
        try:
            for i in range(0, len(names), BATCH):
                enc = tok(prompts[i : i + BATCH], return_tensors="pt", padding=True,
                          add_special_tokens=False).to("cuda")  # fmt: skip
                with torch.no_grad():
                    gen = lm.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
                new = gen[:, enc["input_ids"].shape[1] :]
                for n, ids in zip(names[i : i + BATCH], new, strict=True):
                    text = tok.decode(ids, skip_special_tokens=True).strip()
                    n_tok = int((ids != tok.pad_token_id).sum())
                    lines.append({"name": n, "bio": text, "new_tokens": n_tok})
        finally:
            for h in hooks:
                h.remove()
        if cond["kind"] == "gated":
            for x in lines:
                x["gate_fire_rate"] = stats["fired"] / max(stats["positions"], 1)
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x) + "\n" for x in lines))
        tmp.rename(out)
        volume.commit()
        done.append(cid)
        print(f"{cid}: {len(lines)} bios ({time.time() - t0:.0f}s)")
    return {"done": done, "seconds": round(time.time() - t0)}


def _hedge(sentence: str, extra: tuple) -> bool:
    from hallustream.text import is_refusal

    low = sentence.lower().replace("’", "'")
    return is_refusal(sentence) or any(p in low for p in extra)


def _rep4(text: str) -> float:
    words = re.findall(r"\w+", text.lower())
    grams = list(zip(*[words[i:] for i in range(4)], strict=False))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def _compression(text: str) -> float:
    """zlib-compressed size over raw size: loops compress to a few percent, prose does not."""
    import zlib

    raw = text.encode()
    return len(zlib.compress(raw, 9)) / len(raw) if raw else float("nan")


@app.function(image=image, **GPU)
def score(run: str, cond_ids: list[str]) -> dict:
    import numpy as np
    import pandas as pd

    from hallustream import entities
    from hallustream.detector import _weights_dir
    from hallustream.probe import ADAPTER, Probe, forward
    from hallustream.text import PRONOUNS, is_refusal, sentences

    volume.reload()
    rdir = OUT / run
    (rdir / "score").mkdir(parents=True, exist_ok=True)
    tok, lm = _load_lm()
    wd = _weights_dir("qwen3-4b")
    probe = Probe(sorted(wd.glob("probe_seed*.safetensors")), wd / ADAPTER, device="cuda")
    done, t0 = [], time.time()
    for cid in cond_ids:
        out = rdir / "score" / f"{cid}.parquet"
        if out.exists():
            continue
        recs = []
        for line in (rdir / "gen" / f"{cid}.jsonl").read_text().splitlines():
            r = json.loads(line)
            text = r["bio"]
            rec = {"cond": cid, "name": r["name"], "new_tokens": r["new_tokens"],
                   "n_words": len(text.split()), "rep4": _rep4(text),
                   "compression": _compression(text),
                   "gate_fire_rate": r.get("gate_fire_rate")}  # fmt: skip
            sents = sentences(text) if text.strip() else []
            prim = [_hedge(text[a:b], EXTRA_HEDGE) for a, b in sents]
            broad = [_hedge(text[a:b], EXTRA_HEDGE + BROAD_HEDGE) for a, b in sents]
            rec |= {
                "n_sents": len(sents),
                "hedge_share": float(np.mean(prim)) if sents else np.nan,
                "any_hedge": bool(any(prim)),
                "hedge_share_broad": float(np.mean(broad)) if sents else np.nan,
            }
            keep = [(a, b) for a, b in sents if not is_refusal(text[a:b])]
            spans = entities.find(text, keep, device="cuda") if keep else []
            spans = {(a, b) for a, b in spans if text[a:b].strip().lower() not in PRONOUNS}
            rec["n_details"] = len(spans)
            rec["mean_nll"] = rec["ppl"] = rec["probe_risk"] = np.nan
            if text.strip():
                msgs = [{"role": "user", "content": PROMPT.format(name=r["name"])}]
                fw = forward(lm, tok, probe, msgs, text, **CHAT)
                pos = [i for i, (s, e) in enumerate(fw.offsets) if e > s >= 0 and e <= len(text)]
                if pos:
                    nll = float(np.nanmean(fw.nll[pos]))
                    rec |= {"mean_nll": nll, "ppl": float(np.exp(nll)),
                            "probe_risk": float(fw.probs[pos].mean())}  # fmt: skip
            recs.append(rec)
        pd.DataFrame(recs).to_parquet(out)
        volume.commit()
        done.append(cid)
        print(f"{cid}: scored ({time.time() - t0:.0f}s)")
    return {"done": done, "seconds": round(time.time() - t0)}


@app.function(image=image, volumes={CACHE_DIR: volume}, timeout=60 * 60)
def prepare_judge(run: str, judge_run: str, cond_ids: list[str]) -> dict:
    """Judge requests (the validated biography judge) for the given conditions' biographies."""
    from huggingface_hub import hf_hub_download

    from hallustream.research.factcheck import judge, wiki

    volume.reload()
    w = wiki.WikiDB(Path(hf_hub_download(wiki.DB_REPO, wiki.DB_FILE, repo_type="dataset")))
    reqs, skipped = [], 0
    for cid in cond_ids:
        for line in (OUT / run / "gen" / f"{cid}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not r["bio"].strip():
                skipped += 1
                continue
            ev = wiki.evidence(w.passages(r["name"]), r["bio"])
            reqs.append(judge.bio_request(f"{cid}|{r['name']}", r["name"], ev, r["bio"],
                                          "t1_minimal"))  # fmt: skip
    d = ROOT / "judge" / judge_run
    d.mkdir(parents=True, exist_ok=True)
    (d / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in reqs))
    volume.commit()
    chars = sum(len(x["request"]["contents"][0]["parts"][0]["text"]) for x in reqs)
    return {"requests": len(reqs), "skipped_empty": skipped, "prompt_chars": chars}


def _get(call):
    while True:
        try:
            return call.get(timeout=60)
        except TimeoutError:
            continue
        except (modal.exception.RemoteError, modal.exception.ExecutionError):
            raise
        except Exception as e:  # local network blip
            print(f"retrying after {type(e).__name__}")
            time.sleep(10)


def _fan_out(fn_name: str, run: str, n: int, *extra) -> list:
    conds = json.loads(Path(f"results/steering_pilot/{run}_conditions.json").read_text())
    ids = list(conds)
    fn = modal.Function.from_name("hallustream-steer", fn_name)
    calls = [fn.spawn(run, ids[k::n], *extra) for k in range(n) if ids[k::n]]
    return [_get(c) for c in calls]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prefetch", "stats", "gen", "score", "judge"])
    p.add_argument("args", nargs="*")
    a = p.parse_args()

    def fn(name):
        return modal.Function.from_name("hallustream-steer", name)

    if a.action == "prefetch":
        print(fn("prefetch").remote())
    elif a.action == "stats":
        shards = [f"shard{k:02d}" for k in range(8)]
        calls = [fn("stats_shard").spawn(s) for s in shards]
        print([_get(c) for c in calls])
        print(json.dumps(fn("combine").remote(), indent=1))
    elif a.action == "gen":
        print(_fan_out("generate", a.args[0], int(a.args[1]), git_commit()))
    elif a.action == "score":
        print(_fan_out("score", a.args[0], int(a.args[1])))
    elif a.action == "judge":
        print(json.dumps(fn("prepare_judge").remote(a.args[0], a.args[1], a.args[2:]), indent=1))
