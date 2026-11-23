"""Steering pilot (EVAL_PROTOCOL.md, Steering pilot and its amendment): condition lists.

Run: uv run python -m hallustream.research.steer_pilot conditions <run> <people.json> [gated.json]
writes results/steering_pilot/<run>_conditions.json and <run>_people.json and uploads both to
the Volume as steer/<run>/conditions.json and people.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

OUT = Path("results/steering_pilot")
REAL = ["P", "P_pat", "D_own", "D_tf"]
RANDOM = ["R1", "R2", "R3"]
LEVELS = [2.0**k for k in range(-4, 3)]  # f in {1/16, ..., 4}, times U


def level_name(i: int) -> str:
    return f"L{i}"


def add_conditions(dirs: list[str], u: float) -> dict:
    out = {}
    for d in dirs:
        for i, f in enumerate(LEVELS):
            for sign in (1, -1):
                cid = f"{d}{'+' if sign > 0 else '-'}{level_name(i)}"
                out[cid] = {"kind": "add", "dir": d, "sign": sign, "level": i, "f": f,
                            "norm": f * u}  # fmt: skip
    return out


def build(run: str, u: float, gated: dict | None = None) -> dict:
    conds = {"base": {"kind": "base"}}
    if run.startswith("calib"):
        conds |= add_conditions(REAL + ["R1"], u)
    elif run.startswith("smoke"):
        conds |= {
            "P_pat+L4": {"kind": "add", "dir": "P_pat", "sign": 1, "level": 4, "f": 1.0, "norm": u},
            "R1+L6": {"kind": "add", "dir": "R1", "sign": 1, "level": 6, "f": 4.0, "norm": 4 * u},
            "D_own_rmall": {"kind": "remove", "dir": "D_own", "layers": "all"},
            "P_gate_L4": {"kind": "gated", "dir": "P", "level": 4, "f": 1.0, "norm": u,
                          "tau": 0.5},
        }  # fmt: skip
    else:
        conds |= add_conditions(REAL + RANDOM, u)
        for d in REAL:
            conds[f"{d}_rm21"] = {"kind": "remove", "dir": d, "layers": "21"}
        for d in ("P", "D_own"):
            conds[f"{d}_rmall"] = {"kind": "remove", "dir": d, "layers": "all"}
        for d, i in (gated or {}).items():
            for j in (i, i + 1):
                if j < len(LEVELS):
                    conds[f"{d}_gate_L{j}"] = {"kind": "gated", "dir": d, "level": j,
                                               "f": LEVELS[j], "norm": LEVELS[j] * u,
                                               "tau": 0.5}  # fmt: skip
    return conds


def main() -> None:
    action, run, people_file = sys.argv[1:4]
    assert action == "conditions"
    stats = json.loads((OUT / "stats.json").read_text())
    gated = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else None
    conds = build(run, stats["U"], gated)
    names = [p["name"] for p in json.loads(Path(people_file).read_text())["people"]]
    if run.startswith("smoke"):
        names = names[:2]
    (OUT / f"{run}_conditions.json").write_text(json.dumps(conds, indent=1))
    (OUT / f"{run}_people.json").write_text(json.dumps(names, indent=1))
    for local, remote in ((f"{run}_conditions.json", "conditions.json"),
                          (f"{run}_people.json", "people.json")):  # fmt: skip
        subprocess.run([sys.executable, "-m", "modal", "volume", "put", "-f", "hallustream-cache",
                        str(OUT / local), f"steer/{run}/{remote}"], check=True)  # fmt: skip
    print(f"{run}: {len(conds)} conditions x {len(names)} people")


if __name__ == "__main__":
    main()
