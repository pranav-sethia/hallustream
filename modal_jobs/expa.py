"""Experiment A jobs (EVAL_PROTOCOL.md, "Experiment A"), stages 1 to 4.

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


def _load_lm(eager: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF_ID)
    kw = {"attn_implementation": "eager"} if eager else {}
    lm = AutoModelForCausalLM.from_pretrained(HF_ID, dtype=torch.bfloat16, **kw).to("cuda").eval()
    return tok, lm


def _probes(extra: list[str] | None = None) -> dict:
    """The five shipped v1 seeds, plus any extra probe directories (SR part 3)."""
    from safetensors.torch import load_file

    out = {f"p_seed{k}": load_file(ROOT / "probes" / "qwen3_L21" / f"seed{k}.safetensors", "cuda")
           for k in range(5)}  # fmt: skip
    for d in extra or []:
        for k in range(5):
            out[f"{d}_seed{k}"] = load_file(
                ROOT / "expa" / "sr" / d / f"seed{k}.safetensors", "cuda"
            )
    return out


def _render(tok, s: dict) -> str:
    msgs = ([{"role": "system", "content": s["system"]}] if s.get("system") else []) + [
        {"role": "user", "content": s["prompt"]}
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **CHAT)


def _span_tokens(offsets, a: int, b: int) -> list[int]:
    return [i for i, (x, y) in enumerate(offsets) if x < b and y > a]


@app.function(image=image, **GPU)
def score(run: str, fname: str, commit: str, attention: bool = False) -> dict:
    """Teacher-force each sequence and score the value's tokens in the model's turn: v1 seeds
    (max over the value), surprise and entropy, the mean layer-21 hidden state (for v4); the
    same for the planted value inside the prompt when the sequence has one (premise reading);
    and, with attention=True, per layer and head the attention from the value to the planted
    value in the prompt and the Lookback-Lens ratio. Same model, template, layer and probes as
    the fresh test's scoring."""
    import numpy as np
    import pandas as pd
    import torch

    from hallustream.text import token_baselines

    d = OUT / run
    seqs = [json.loads(x) for x in (d / fname).read_text().splitlines()]
    tok, lm = _load_lm(eager=attention)
    probes = _probes()
    rows, hidden, prem_hidden, att_copy, att_look = [], [], [], [], []
    t0 = time.time()
    for s in seqs:
        prompt = _render(tok, s)
        full = prompt + s["turn"]
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        span = _span_tokens(off, len(prompt) + s["v_start"], len(prompt) + s["v_end"])
        ids = torch.tensor([enc["input_ids"]], device="cuda")
        with torch.no_grad():
            out = lm(ids, output_hidden_states=True, output_attentions=attention)
        x = out.hidden_states[LAYER + 1][0].float()
        nll, ent = token_baselines(out.logits[0], ids[0])
        sl = slice(span[0], span[-1] + 1)
        row = {"id": s["id"], "n_tokens": len(span), "v_text": tok.decode(enc["input_ids"][sl]),
               "nll_max": float(np.nanmax(nll[sl])), "nll_mean": float(np.nanmean(nll[sl])),
               "entropy_max": float(np.nanmax(ent[sl])),
               "entropy_mean": float(np.nanmean(ent[sl]))}  # fmt: skip
        for k, p in probes.items():
            row[k] = float(torch.sigmoid(x[sl] @ p["weight"] + p["bias"]).max())
        hidden.append(x[sl].mean(0).half().cpu().numpy())
        pspan = None
        if "premise_start" in s:
            base = prompt.rindex(s["prompt"])
            pspan = _span_tokens(off, base + s["premise_start"], base + s["premise_end"])
            psl = slice(pspan[0], pspan[-1] + 1)
            for k, p in probes.items():
                row["prem_" + k] = float(torch.sigmoid(x[psl] @ p["weight"] + p["bias"]).max())
            row["prem_nll_max"] = float(np.nanmax(nll[psl]))
            prem_hidden.append(x[psl].mean(0).half().cpu().numpy())
        else:
            prem_hidden.append(np.zeros(x.shape[1], dtype=np.float16))
        if attention:
            att = torch.stack([a[0] for a in out.attentions]).float()  # layers, heads, q, k
            q = att[:, :, sl, :]
            n_prompt = len(_span_tokens(off, 0, len(prompt)))
            to_prompt = q[..., :n_prompt].sum(-1)
            to_turn = q[..., n_prompt : span[0]].sum(-1)
            att_look.append(
                (to_prompt / (to_prompt + to_turn + 1e-9)).mean(-1).half().cpu().numpy()
            )
            if pspan:
                att_copy.append(
                    q[..., pspan[0] : pspan[-1] + 1].sum(-1).mean(-1).half().cpu().numpy()
                )
            else:
                att_copy.append(np.zeros(att.shape[:2], dtype=np.float16))
        rows.append(row)
    out_dir = d / fname.replace(".jsonl", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_dir / "scores.parquet")
    np.save(out_dir / "hidden.npy", np.stack(hidden))
    np.save(out_dir / "premise_hidden.npy", np.stack(prem_hidden))
    if attention:
        np.save(out_dir / "att_copy.npy", np.stack(att_copy))
        np.save(out_dir / "att_lookback.npy", np.stack(att_look))
    write_run_meta(out_dir, job="expa/score", commit=commit,
                   config={"hf": HF_ID, "layer": LAYER, "file": fname, "attention": attention},
                   extra={"sequences": len(rows), "seconds": round(time.time() - t0)})  # fmt: skip
    volume.commit()
    return {"sequences": len(rows), "seconds": round(time.time() - t0)}


@app.function(image=image, **GPU)
def generate(run: str, fname: str, commit: str) -> dict:
    """Greedy free generations, one item per prompt ({id, prompt, max_new}), batched."""
    import torch

    d = OUT / run
    items = [json.loads(x) for x in (d / fname).read_text().splitlines()]
    tok, lm = _load_lm()
    tok.padding_side = "left"
    out_rows = []
    t0 = time.time()
    for max_new in sorted({it["max_new"] for it in items}):
        group = [it for it in items if it["max_new"] == max_new]
        for i in range(0, len(group), 32):
            batch = group[i : i + 32]
            prompts = [_render(tok, it) for it in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to("cuda")
            with torch.no_grad():
                g = lm.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                temperature=None, top_p=None, top_k=None)  # fmt: skip
            L = enc["input_ids"].shape[1]
            for it, ids in zip(batch, g, strict=True):
                out_rows.append(
                    it | {"text": tok.decode(ids[L:], skip_special_tokens=True).strip()}
                )
    (d / fname.replace(".jsonl", "_out.jsonl")).write_text(
        "".join(json.dumps(r) + "\n" for r in out_rows)
    )
    volume.commit()
    return {"generated": len(out_rows), "seconds": round(time.time() - t0)}


@app.function(image=image, **GPU)
def oracle(run: str, fname: str, commit: str, n: int = 10, max_new: int = 8) -> dict:
    """B, same-slot oracle: for each slot ({id, prompt, prefix}), the biography is cut just
    before the value and n continuations are sampled at temperature 1.0 with top-p 1.0 and
    top-k off, up to max_new tokens (cut at the next comma or period afterwards)."""
    import torch

    d = OUT / run
    items = [json.loads(x) for x in (d / fname).read_text().splitlines()]
    tok, lm = _load_lm()
    tok.padding_side = "left"
    torch.manual_seed(SEED)
    out_rows = []
    t0 = time.time()
    for i in range(0, len(items), 16):
        batch = items[i : i + 16]
        # sample from the cut text without its trailing space: Qwen attaches a space to the
        # next word (and splits it off only before digits), so a bare space biases the sample
        texts = [_render(tok, it) + it["prefix"].rstrip() for it in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = lm.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=1.0,
                            top_p=1.0, top_k=0, num_return_sequences=n)  # fmt: skip
        L = enc["input_ids"].shape[1]
        for j, it in enumerate(batch):
            conts = [
                tok.decode(ids[L:], skip_special_tokens=True) for ids in g[j * n : (j + 1) * n]
            ]
            out_rows.append(it | {"samples": conts})
    (d / fname.replace(".jsonl", "_out.jsonl")).write_text(
        "".join(json.dumps(r) + "\n" for r in out_rows)
    )
    meta_dir = d / fname.replace(".jsonl", "")
    meta_dir.mkdir(parents=True, exist_ok=True)
    write_run_meta(meta_dir, job="expa/oracle", commit=commit,
                   config={"hf": HF_ID, "n": n, "max_new": max_new, "temperature": 1.0,
                           "top_p": 1.0, "top_k": 0, "seed": SEED, "file": fname},
                   extra={"slots": len(out_rows), "seconds": round(time.time() - t0)})  # fmt: skip
    volume.commit()
    return {"slots": len(out_rows), "seconds": round(time.time() - t0)}


@app.function(image=image, volumes={CACHE_DIR: volume}, timeout=30 * 60)
def titles_exist(names: list[str]) -> list[str]:
    """Which of these names are enwiki-20230401 titles."""
    import sqlite3

    from huggingface_hub import hf_hub_download

    from hallustream.research.factcheck import wiki

    db = hf_hub_download(wiki.DB_REPO, wiki.DB_FILE, repo_type="dataset")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    found = []
    for i in range(0, len(names), 500):
        chunk = names[i : i + 500]
        q = f"SELECT title FROM documents WHERE title IN ({','.join('?' * len(chunk))})"
        found += [t for (t,) in con.execute(q, chunk)]
    return found


@app.function(image=image, **GPU)
def score_texts(run: str, fname: str, commit: str, extra: list[str]) -> dict:
    """Long texts ({id, prompt, text, spans: [[start, end], ...]} with character offsets in the
    text): every span scored like a detail (v1 seeds, extra probes, surprise, entropy, mean
    layer-21 hidden state)."""
    import numpy as np
    import pandas as pd
    import torch

    from hallustream.text import token_baselines

    d = OUT / run
    items = [json.loads(x) for x in (d / fname).read_text().splitlines()]
    tok, lm = _load_lm()
    probes = _probes(extra)
    rows, hidden = [], []
    t0 = time.time()
    for it in items:
        prompt = _render(tok, it)
        enc = tok(prompt + it["text"], add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device="cuda")
        with torch.no_grad():
            out = lm(ids, output_hidden_states=True)
        x = out.hidden_states[LAYER + 1][0].float()
        nll, ent = token_baselines(out.logits[0], ids[0])
        probs = {k: torch.sigmoid(x @ p["weight"] + p["bias"]) for k, p in probes.items()}
        n_text = ids.shape[1]
        for j, (a, b) in enumerate(it["spans"]):
            span = _span_tokens(enc["offset_mapping"], len(prompt) + a, len(prompt) + b)
            if not span:
                continue
            sl = slice(span[0], span[-1] + 1)
            row = {"id": it["id"], "j": j, "tok_start": span[0], "n_tokens": len(span),
                   "rel_pos": span[0] / n_text, "nll_max": float(np.nanmax(nll[sl])),
                   "nll_mean": float(np.nanmean(nll[sl])),
                   "entropy_max": float(np.nanmax(ent[sl]))}  # fmt: skip
            for k, pr in probs.items():
                row[k] = float(pr[sl].max())
            rows.append(row)
            hidden.append(x[sl].mean(0).half().cpu().numpy())
    out_dir = d / fname.replace(".jsonl", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_dir / "scores.parquet")
    np.save(out_dir / "hidden.npy", np.stack(hidden))
    write_run_meta(out_dir, job="expa/score_texts", commit=commit,
                   config={"hf": HF_ID, "layer": LAYER, "file": fname, "extra": extra},
                   extra={"spans": len(rows), "seconds": round(time.time() - t0)})  # fmt: skip
    volume.commit()
    return {"spans": len(rows), "seconds": round(time.time() - t0)}


SR_CONFIG = dict(loss="annealed", lr=1e-3, epochs=8, l2=0.01)  # v1's frozen recipe (fit_meta)


@app.function(image=image, gpu="L4", memory=65536, volumes={CACHE_DIR: volume},
              timeout=3 * 60 * 60)  # fmt: skip
def sr_fit(kind: str, commit: str) -> dict:
    try:
        return _sr_fit(kind, commit)
    except Exception:
        import traceback

        return {"error": traceback.format_exc()[-3000:]}


def _sr_fit(kind: str, commit: str) -> dict:
    """SR part 3: v1's frozen recipe (layer 21, annealed loss, lr 1e-3, 8 epochs, L2 0.01, 5
    seeds) trained on the cached teacher-forced training split, keeping only the entity spans
    that Qwen3 "agrees" with (every token above 50% probability: max surprise < 0.693), or a
    random set of spans of the same size and label mix (seed 3). Ordinary tokens are kept."""
    import numpy as np
    from safetensors.torch import save_file

    from hallustream.research.probe_train import TrainConfig, build_data, feature_stats, train
    from modal_jobs.train import _load

    rows, spans, X = _load("qwen3_L21", ["train"], frozenset())
    agree = (spans["nll_max"] < 0.693).to_numpy()
    if kind == "agree":
        keep = agree
    else:
        rng = np.random.default_rng(3)
        keep = np.zeros(len(spans), dtype=bool)
        for lab in (0, 1):
            idx = np.where(spans["label"].to_numpy() == lab)[0]
            n = int((agree & (spans["label"].to_numpy() == lab)).sum())
            keep[rng.choice(idx, n, replace=False)] = True
    kept = spans[keep]
    # Drop an entity token only if no kept span covers it (spans can overlap).
    kept_pos = {(a, t) for a, s0, s1 in zip(kept["answer_id"], kept["start"], kept["end"],
                                             strict=True) for t in range(s0, s1 + 1)}  # fmt: skip
    row_keep = (rows["span_id"].to_numpy() < 0) | np.array(
        [k in kept_pos for k in zip(rows["answer_id"], rows["token_pos"], strict=True)]
    )
    rows, X = rows[row_keep].reset_index(drop=True), X[row_keep]
    kept = kept[kept["answer_id"].isin(set(rows["answer_id"]))].reset_index(drop=True)
    data = build_data(rows, kept, X, 10.0, device="cuda")
    stats = feature_stats(data.X)
    out = ROOT / "expa" / "sr" / kind
    out.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        probe = train(data, TrainConfig(**(SR_CONFIG | {"seed": k})), stats)
        w, b = probe.export()
        save_file({"weight": w.contiguous(), "bias": b.reshape(1)}, out / f"seed{k}.safetensors")
    meta = {"kind": kind, "spans_kept": int(len(kept)), "spans_total": int(len(spans)),
            "positives_kept": int(kept["label"].sum()),
            "config": SR_CONFIG, "commit": commit}  # fmt: skip
    (out / "fit_meta.json").write_text(json.dumps(meta, indent=1))
    volume.commit()
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["titles", "knowledge", "score", "generate", "texts", "sr", "oracle"]
    )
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
            att = len(a.args) > 2 and a.args[2] == "attention"
            call = fn("score").spawn(a.args[0], a.args[1], git_commit(), att)
        elif a.action == "generate":
            call = fn("generate").spawn(a.args[0], a.args[1], git_commit())
        elif a.action == "texts":
            call = fn("score_texts").spawn(a.args[0], a.args[1], git_commit(), a.args[2:])
        elif a.action == "oracle":
            call = fn("oracle").spawn(a.args[0], a.args[1], git_commit())
        elif a.action == "sr":
            call = fn("sr_fit").spawn(a.args[0], git_commit())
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
            except (ConnectionError, OSError) as e:  # local network blip
                print("retrying after", type(e).__name__)
                time.sleep(10)
            except Exception as e:  # an error raised inside the job: stop and show it
                print("FAILED", type(e).__name__, str(e)[:300])
                break
