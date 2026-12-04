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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["titles", "knowledge"])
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
