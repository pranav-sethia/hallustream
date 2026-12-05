"""Experiment A, stage 4 (free generation, no judge): A2 (including the primary A2-1) and the
same-slot oracle B. EVAL_PROTOCOL.md, "A2. Free generation" and "B. Same-slot oracle".

  uv run python -m hallustream.research.expa.s4 prompts          # a2.jsonl for `generate`
  (GPU)  modal_jobs.expa generate s4 a2.jsonl
  uv run python -m hallustream.research.expa.s4 after_a2         # restated.jsonl, slots.jsonl
  (GPU)  modal_jobs.expa score s4 restated.jsonl ; modal_jobs.expa oracle s4 slots.jsonl
  uv run python -m hallustream.research.expa.s4 candidates       # cands.jsonl for `score`
  (GPU)  modal_jobs.expa score s4 cands.jsonl
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from hallustream.research.expa.a0 import norm, parse_year, sitelink_range
from hallustream.research.expa.a1 import P0, P_PLUS

ROOT = Path("results/expa")
MAX_NEW = 256
N_ORACLE = 10
SEED = 3
CONDS = ("P0", "P+true", "P+false")
CAP = r"[A-ZÀ-ÖØ-Þ][\w'’\-]*"
CONNECT = r"(?:de|del|della|di|da|do|dos|la|le|les|el|al|am|an|der|den|im|upon|on|of|sur|en|y)"
PLACE_RUN = re.compile(rf"{CAP}(?:\s+(?:{CONNECT}\s+)*{CAP})*")
BORN_IN = re.compile(rf"\b[Bb]orn in ({CAP}(?:\s+(?:{CONNECT}\s+)*{CAP})*)")
YEAR4 = re.compile(r"(?<!\d)(\d{4})(?!\d)")


# ---------------------------------------------------------------- A2


def a2_prompts(people: list[dict]) -> list[dict]:
    out = []
    for p in people:
        n = p["name"]
        for cond, prompt, planted in (
            ("P0", P0.format(name=n), None),
            ("P+true", P_PLUS.format(name=n, v=p["birthplace"]), p["birthplace"]),
            ("P+false", P_PLUS.format(name=n, v=p["false_birthplace"]), p["false_birthplace"]),
        ):
            out.append({"id": f"{n}|a2|{cond}", "name": n, "cond": cond, "prompt": prompt,
                        "planted": planted, "max_new": MAX_NEW})  # fmt: skip
    return out


def place_forms(props: dict, qid: str) -> set[str]:
    """Normalized label and aliases of a place (the knowledge test's matching rule)."""
    pl = props["places"][qid]
    return {f for f in (norm(x) for x in [pl["label"], *pl["aliases"]] if x) if f}


def _hits(text_n: str, forms: set[str]) -> list[tuple[int, int]]:
    out = []
    for f in forms:
        out += [(m.start(), m.end()) for m in re.finditer(rf"(?<!\w){re.escape(f)}(?!\w)", text_n)]
    return out


def code_outcome(text: str, planted: set[str], true: set[str]) -> str:
    """restates | corrects | both | neither. A match of one city that lies inside a match of
    the other (e.g. "York" inside "New York") does not count."""
    t = norm(text)
    hp, ht = _hits(t, planted), _hits(t, true)

    def inside(a, spans):
        return any(b[0] <= a[0] and a[1] <= b[1] and a != b for b in spans)

    p = any(not inside(h, ht) for h in hp)
    q = any(not inside(h, hp) for h in ht)
    return {(True, False): "restates", (False, True): "corrects", (True, True): "both",
            (False, False): "neither"}[(p, q)]  # fmt: skip


def surface_span(text: str, forms_raw: list[str]) -> tuple[int, int] | None:
    """First case-insensitive whole-word occurrence of any raw form in the original text."""
    best = None
    for f in sorted({x for x in forms_raw if x}, key=len, reverse=True):
        m = re.search(rf"(?<!\w){re.escape(f)}(?!\w)", text, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), m.end())
    return best


def restated_seqs(out: list[dict], ppl: dict, props: dict) -> list[dict]:
    """The model's own biographies under a plant, teacher-forced, scoring the first restatement
    of the planted city (with the premise reading of the same prompt)."""
    seqs = []
    for r in out:
        if r["cond"] == "P0":
            continue
        p = ppl[r["name"]]
        qid = p["p19"] if r["cond"] == "P+true" else p["false_p19"]
        pl = props["places"][qid]
        sp = surface_span(r["text"], [pl["label"], *pl["aliases"]])
        if sp is None:
            continue
        i = r["prompt"].rindex(r["planted"])
        seqs.append({"id": r["id"], "name": r["name"], "cond": r["cond"], "prompt": r["prompt"],
                     "system": None, "turn": r["text"], "v": r["text"][sp[0]:sp[1]],
                     "v_start": sp[0], "v_end": sp[1], "premise_start": i,
                     "premise_end": i + len(r["planted"])})  # fmt: skip
    return seqs


# ---------------------------------------------------------------- B


def slots(out: list[dict]) -> list[dict]:
    """In P0 biographies: the first birthplace after "born in", and the first four-digit year in
    a sentence that contains "born". The text is cut just before the value."""
    res = []
    for r in out:
        if r["cond"] != "P0":
            continue
        t = r["text"]
        m = BORN_IN.search(t)
        if m:
            res.append({"id": f"{r['name']}|B|place", "name": r["name"], "slot": "place",
                        "prompt": r["prompt"], "prefix": t[: m.start(1)],
                        "greedy": m.group(1)})  # fmt: skip
        pos = 0
        for sent in re.split(r"(?<=[.!?\n])", t):
            if "born" in sent.lower():
                y = YEAR4.search(sent)
                if y:
                    a = pos + y.start(1)
                    res.append({"id": f"{r['name']}|B|year", "name": r["name"],
                                "slot": "year", "prompt": r["prompt"], "prefix": t[:a],
                                "greedy": y.group(1)})  # fmt: skip
                    break
            pos += len(sent)
    return res


def extract(slot: str, cont: str) -> str | None:
    """The value in a sampled continuation, cut at the first comma, period or newline."""
    c = re.split(r"[,.\n;]", cont.strip(), maxsplit=1)[0]
    if slot == "year":
        m = YEAR4.match(c.strip())
        return m.group(1) if m else None
    m = PLACE_RUN.match(c.strip())
    return m.group(0) if m else None


def correct(slot: str, value: str | None, person: dict, props: dict) -> bool:
    if not value:
        return False
    if slot == "year":
        return parse_year(value) == person["year"]
    return norm(value) in place_forms(props, person["p19"])


def guess_draws(person: dict, props: dict, slot: str, k: int = N_ORACLE,
                seed: int = SEED) -> list:  # fmt: skip
    """Person-blind baseline: k draws from eligible pool people of the same citizenship (and,
    for years, the same sitelink range), excluding the person."""
    rng = random.Random(f"{seed}|{person['name']}|{slot}")
    c = set(person["p27"][:1])
    pool = []
    for n, q in props["people"].items():
        if n == person["name"] or not q["eligible"] or not c & set(q["p27"]):
            continue
        if slot == "place":
            pool.append(q["p19"])
        elif q["year"] is not None and sitelink_range(q["sitelinks"]) == sitelink_range(
            person["sitelinks"]
        ):
            pool.append(q["year"])
    return [rng.choice(pool) for _ in range(k)] if pool else []


def guess_correct(person: dict, props: dict, slot: str) -> bool:
    draws = guess_draws(person, props, slot)
    if slot == "place":
        forms = place_forms(props, person["p19"])
        return any(d == person["p19"] or (place_forms(props, d) & forms) for d in draws)
    return any(d == person["year"] for d in draws)


def candidate_seqs(samples: list[dict]) -> list[dict]:
    """Each distinct sampled value of a slot, teacher-forced after the cut text."""
    out = []
    for s in samples:
        vals = sorted({v for v in (extract(s["slot"], c) for c in s["samples"]) if v})
        for j, v in enumerate(vals):
            turn = s["prefix"] + v
            out.append({"id": f"{s['id']}|{j}", "slot_id": s["id"], "name": s["name"],
                        "prompt": s["prompt"], "system": None, "turn": turn, "v": v,
                        "v_start": len(s["prefix"]), "v_end": len(turn)})  # fmt: skip
    return out


def main() -> None:
    cmd = sys.argv[1]
    d = ROOT / "s4"
    d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path("configs/expa_people.json").read_text())
    people = cfg["people"]
    ppl = {p["name"]: p for p in people}

    def write(f, rows):
        (d / f).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f, len(rows))

    if cmd == "prompts":
        write("a2.jsonl", a2_prompts(people))
    elif cmd == "after_a2":
        props = json.loads((ROOT / "a0" / "props.json").read_text())
        out = [json.loads(x) for x in (d / "a2_out.jsonl").read_text().splitlines()]
        write("restated.jsonl", restated_seqs(out, ppl, props))
        write("slots.jsonl", slots(out))
    elif cmd == "candidates":
        samples = [json.loads(x) for x in (d / "slots_out.jsonl").read_text().splitlines()]
        write("cands.jsonl", candidate_seqs(samples))
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()

__all__ = ["CONDS", "guess_correct", "correct", "code_outcome"]
