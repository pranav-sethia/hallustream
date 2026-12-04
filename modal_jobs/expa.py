"""Experiment A jobs (EVAL_PROTOCOL.md, "Experiment A"). Stage 1 (A0) only for now.

Deploy once:  uv run modal deploy modal_jobs/expa.py
Then:         uv run python -m modal_jobs.expa titles <out.json> [n] [seed]
              (upload candidates.json to /cache/expa/<run>/ with `modal volume put`)
              uv run python -m modal_jobs.expa knowledge <run>
              (download /cache/expa/<run>/answers.jsonl with `modal volume get`)

The knowledge test asks each candidate two questions (birthplace, birth year), greedy plus 5
samples at temperature 0.7 with the model's default top-p and top-k, at most 12 new tokens.
Answers are appended to answers.jsonl; finished (person, question) pairs are skipped on re-runs.
"""

import argparse
import json
import time
from pathlib import Path

import modal

from modal_jobs.common import CACHE_DIR, git_commit, image, volume, write_run_meta

app = modal.App("hallustream-expa")
ROOT = Path(CACHE_DIR)
OUT = ROOT / "expa"
HF_ID = "Qwen/Qwen3-4B-Instruct-2507"
CHAT = dict(enable_thinking=False)  # same template settings as everywhere else
MAX_NEW = 12
N_SAMPLES = 5
TEMPERATURE = 0.7
BATCH = 64
SEED = 3
LAYER = 21  # the probe's layer; hidden_states[LAYER + 1] is that layer's output
GPU = dict(gpu="L4", memory=32768, volumes={CACHE_DIR: volume}, timeout=2 * 60 * 60)


@app.function(image=image, volumes={CACHE_DIR: volume}, timeout=30 * 60)
def titles(n: int, seed: int) -> list[str]:
    """The same random enwiki-20230401 titles as the fresh test (bios.sample_titles)."""
    from huggingface_hub import hf_hub_download

    from hallustream.research.factcheck import wiki
    from modal_jobs.bios import sample_titles

    db = hf_hub_download(wiki.DB_REPO, wiki.DB_FILE, repo_type="dataset")
    return sample_titles.local(db, n, seed)


@app.function(image=image, **GPU)
def knowledge(run: str, commit: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from hallustream.research.expa.a0 import PLACE_Q, YEAR_Q

    d = OUT / run
    people = json.loads((d / "candidates.json").read_text())
    out = d / "answers.jsonl"
    done = set()
    if out.exists():
        done = {(r["name"], r["q"]) for r in map(json.loads, out.read_text().splitlines())}
    items = [(p["name"], q, tmpl) for p in people for q, tmpl in (("place", PLACE_Q),
             ("year", YEAR_Q)) if (p["name"], q) not in done]  # fmt: skip

    tok = AutoTokenizer.from_pretrained(HF_ID, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.bfloat16).to("cuda").eval()
    gc = lm.generation_config
    torch.manual_seed(SEED)
    t0 = time.time()
    for i in range(0, len(items), BATCH):
        batch = items[i : i + BATCH]
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": tmpl.format(name=n)}],
                                    tokenize=False, add_generation_prompt=True, **CHAT)
            for n, _, tmpl in batch
        ]  # fmt: skip
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        L = enc["input_ids"].shape[1]
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                            temperature=None, top_p=None, top_k=None)  # fmt: skip
            s = lm.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True,
                            temperature=TEMPERATURE, top_p=gc.top_p, top_k=gc.top_k,
                            num_return_sequences=N_SAMPLES)  # fmt: skip

        def dec(ids, start=L):
            return tok.decode(ids[start:], skip_special_tokens=True).strip()

        with out.open("a") as f:
            for j, (n, q, _) in enumerate(batch):
                samples = [dec(s[j * N_SAMPLES + k]) for k in range(N_SAMPLES)]
                rec = {"name": n, "q": q, "greedy": dec(g[j]), "samples": samples}
                f.write(json.dumps(rec) + "\n")
        if (i // BATCH) % 10 == 0:
            volume.commit()
            print(f"{i + len(batch)}/{len(items)} ({time.time() - t0:.0f}s)")
    volume.commit()
    n_lines = len(out.read_text().splitlines())
    meta = {"hf": HF_ID, "max_new_tokens": MAX_NEW, "samples": N_SAMPLES,
            "temperature": TEMPERATURE, "top_p": gc.top_p, "top_k": gc.top_k, "seed": SEED,
            "batch": BATCH}  # fmt: skip
    write_run_meta(d, job="expa/knowledge", commit=commit, config=meta,
                   extra={"answers": n_lines, "seconds": round(time.time() - t0)})  # fmt: skip
    volume.commit()
    return {"answers": n_lines, "new": len(items), "seconds": round(time.time() - t0)}


@app.function(image=image, **GPU)
def score(run: str, fname: str, commit: str) -> dict:
    """Teacher-force each A1 sequence and score the planted value's tokens: the five v1 seeds
    (max over the value), surprise and entropy, and the mean layer-21 hidden state (for v4).
    Same model, chat template, layer indexing and probes as the fresh test's scoring."""
    import numpy as np
    import pandas as pd
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from hallustream.text import token_baselines

    d = OUT / run
    seqs = [json.loads(x) for x in (d / fname).read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained(HF_ID)
    lm = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.bfloat16).to("cuda").eval()
    probes = {k: load_file(ROOT / "probes" / "qwen3_L21" / f"seed{k}.safetensors", "cuda")
              for k in range(5)}  # fmt: skip
    rows, hidden = [], []
    t0 = time.time()
    for s in seqs:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": s["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            **CHAT,
        )
        full = prompt + s["turn"]
        a, b = len(prompt) + s["v_start"], len(prompt) + s["v_end"]
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        span = [i for i, (x, y) in enumerate(enc["offset_mapping"]) if x < b and y > a]
        ids = torch.tensor([enc["input_ids"]], device="cuda")
        with torch.no_grad():
            out = lm(ids, output_hidden_states=True)
        x = out.hidden_states[LAYER + 1][0].float()
        nll, ent = token_baselines(out.logits[0], ids[0])
        sl = slice(span[0], span[-1] + 1)
        row = {"id": s["id"], "n_tokens": len(span),
               "v_text": tok.decode(enc["input_ids"][sl]),
               "nll_max": float(np.nanmax(nll[sl])), "nll_mean": float(np.nanmean(nll[sl])),
               "entropy_max": float(np.nanmax(ent[sl])),
               "entropy_mean": float(np.nanmean(ent[sl]))}  # fmt: skip
        for k, p in probes.items():
            row[f"p_seed{k}"] = float(torch.sigmoid(x[sl] @ p["weight"] + p["bias"]).max())
        rows.append(row)
        hidden.append(x[sl].mean(0).half().cpu().numpy())
    out_dir = d / fname.replace(".jsonl", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_dir / "scores.parquet")
    np.save(out_dir / "hidden.npy", np.stack(hidden))
    write_run_meta(out_dir, job="expa/score", commit=commit,
                   config={"hf": HF_ID, "layer": LAYER, "file": fname},
                   extra={"sequences": len(rows), "seconds": round(time.time() - t0)})  # fmt: skip
    volume.commit()
    return {"sequences": len(rows), "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["titles", "knowledge", "score"])
    p.add_argument("args", nargs="*")
    a = p.parse_args()

    def fn(name):
        return modal.Function.from_name("hallustream-expa", name)

    if a.action == "titles":
        n = int(a.args[1]) if len(a.args) > 1 else 100_000
        seed = int(a.args[2]) if len(a.args) > 2 else 2
        t = fn("titles").spawn(n, seed).get()
        Path(a.args[0]).write_text(json.dumps(t))
        print(len(t), "titles")
    else:
        if a.action == "score":
            call = fn("score").spawn(a.args[0], a.args[1], git_commit())
        else:
            call = fn("knowledge").spawn(a.args[0], git_commit())
        print("spawned", call.object_id)
        while True:
            try:
                print(json.dumps(call.get(timeout=60)))
                break
            except TimeoutError:
                continue
            except (modal.exception.RemoteError, modal.exception.ExecutionError) as e:
                print("FAILED", str(e)[:300])
                break
            except Exception as e:  # local network blip
                print("retrying after", type(e).__name__)
                time.sleep(10)
