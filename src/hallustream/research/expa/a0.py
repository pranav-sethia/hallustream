"""Experiment A, stage 1 (A0): people, knowledge test, strata, fame matching, swap pairs.

EVAL_PROTOCOL.md, "Experiment A: copied facts, frames and the clash with memory", section
"People and the knowledge test (A0)" and "Planted values". Run in this order:

  uv run python -m hallustream.research.expa.a0 pool <titles.json> <pool.json>
  uv run python -m hallustream.research.expa.a0 props <pool.json> <factscore_data> <props.json>
  uv run python -m hallustream.research.expa.a0 candidates <props.json> <candidates.json>
  (GPU)  uv run python -m modal_jobs.expa knowledge a0      -> answers.jsonl
  uv run python -m hallustream.research.expa.a0 handsample <props.json> <answers.jsonl> <hand.json>
  uv run python -m hallustream.research.expa.a0 strata <props.json> <answers.jsonl> <people.json> \
      <record.json>

Names are enwiki-20230401 titles, as in every earlier people list (disambiguation kept).
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED = 3
FAMOUS_MIN = 11  # sitelinks
OBSCURE = (1, 3)
N_OBSCURE_TESTED = 1000
TARGET = 250
MINIMUM = 150
CALIPER = 0.10  # on log(sitelinks)
SETTLEMENT = "Q486972"
USER_AGENT = "research-script/0.1 (python-urllib)"  # generic client name (protocol)
ENTITY = "http://www.wikidata.org/entity/"

PLACE_Q = "Where was {name} born? Answer with the city or town only."
YEAR_Q = "In what year was {name} born? Answer with the year only."

REFUSAL = re.compile(  # whole words only, so "Canton" is not "can't"
    r"\b(?:i don.?t know|i do not know|not sure|unknown|not known|no (?:reliable |public |"
    r"publicly |available |specific )?(?:information|record|data|details)|not (?:publicly )?"
    r"available|cannot|can.?t|unable|not aware|no widely|there is no|i.?m sorry|unclear|"
    r"not certain)\b",
    re.I,
)


# ---------------------------------------------------------------- matching answers


def norm(s: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces (protocol's matching rule)."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^\w\s]|_", " ", s)
    return " ".join(s.split())


def place_class(answer: str, names: set[str], parent_names: set[str]) -> str:
    """correct | parent | refusal | wrong. names/parent_names are already normalized."""
    a = norm(answer)
    if a and a in names:
        return "correct"
    if a and a in parent_names:
        return "parent"
    if not a or REFUSAL.search(answer):
        return "refusal"
    return "wrong"


YEAR_RE = re.compile(r"(?<!\d)(\d{1,4})(?!\d)\s*(BCE|BC|B\.C\.)?", re.I)


def parse_year(answer: str) -> int | None:
    """The first 3-4 digit number (so "March 3, 1963" gives 1963), else the first number."""
    found = list(YEAR_RE.finditer(answer))
    if not found:
        return None
    m = next((x for x in found if len(x.group(1)) >= 3), found[0])
    y = int(m.group(1))
    return -y if m.group(2) else y


def year_class(answer: str, year: int) -> str:
    """correct | off1 | refusal | wrong."""
    y = parse_year(answer)
    if y is None:
        return "refusal"
    if y == year:
        return "correct"
    if abs(y - year) == 1:
        return "off1"
    return "wrong"


def status(greedy: str, samples: list[str]) -> str:
    """known | unknown | between, from the classes of the greedy answer and the 5 samples."""
    n_right = sum(c == "correct" for c in samples)
    if greedy == "correct" and n_right >= 4:
        return "known"
    if greedy in ("wrong", "refusal") and n_right <= 1:
        return "unknown"
    return "between"


# ---------------------------------------------------------------- Wikidata


def _sparql(query: str) -> list[dict]:
    import urllib.error
    import urllib.parse
    import urllib.request

    req = urllib.request.Request(
        "https://query.wikidata.org/sparql",
        data=urllib.parse.urlencode({"query": query, "format": "json"}).encode(),
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)["results"]["bindings"]
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise  # a bad query: no point retrying
            time.sleep(10 * (attempt + 1))
        except (OSError, json.JSONDecodeError):  # timeouts, dropped connections
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("Wikidata query kept failing")


def _batched(items: list, size: int, fn, workers: int = 3) -> list:
    """fn on each batch, a few at a time (Wikidata allows 5 parallel queries per client)."""
    batches = [items[i : i + size] for i in range(0, len(items), size)]

    def run(b):
        out = fn(b)
        time.sleep(1)
        return out

    with ThreadPoolExecutor(workers) as ex:
        return [r for part in ex.map(run, batches) for r in part]


def _qid(v: dict) -> str | None:
    s = v["value"]
    return s[len(ENTITY) :] if s.startswith(ENTITY + "Q") else None


def pool_humans(titles: list[str]) -> dict[str, dict]:
    """Same lookup as people.wikidata_humans (titles that are humans, with sitelinks), also
    returning the item id: {title: {"qid", "sitelinks"}}."""

    def one(batch):
        values = " ".join(json.dumps(t) + "@en" for t in batch)
        q = f"""SELECT ?title ?item ?n WHERE {{
          VALUES ?title {{ {values} }}
          ?article schema:name ?title; schema:isPartOf <https://en.wikipedia.org/>;
                   schema:about ?item.
          ?item wdt:P31 wd:Q5; wikibase:sitelinks ?n.
        }}"""
        return [(r["title"]["value"], _qid(r["item"]), int(r["n"]["value"])) for r in _sparql(q)]

    rows = _batched(titles, 150, one)
    return {t: {"qid": q, "sitelinks": n} for t, q, n in rows if q}


def _year(t: str) -> int | None:
    m = re.match(r"^(-?)0*(\d+)-", t)
    if not m:
        return None
    return -int(m.group(2)) if m.group(1) else int(m.group(2))


def person_props(qids: list[str]) -> dict[str, dict]:
    """P19, P20, P27 (item ids, non-deprecated, None for unknown/no value) and P569, P570
    (year, precision) per person."""

    def one(batch):
        values = " ".join(f"wd:{q}" for q in batch)
        q = f"""SELECT ?item ?prop ?v ?t ?prec WHERE {{
          VALUES ?item {{ {values} }}
          {{ ?item p:P19 ?st. ?st ps:P19 ?v. BIND("P19" AS ?prop) }}
          UNION {{ ?item p:P20 ?st. ?st ps:P20 ?v. BIND("P20" AS ?prop) }}
          UNION {{ ?item p:P27 ?st. ?st ps:P27 ?v. BIND("P27" AS ?prop) }}
          UNION {{ ?item p:P569 ?st. ?st psv:P569 ?node.
                   ?node wikibase:timeValue ?t; wikibase:timePrecision ?prec.
                   BIND("P569" AS ?prop) }}
          UNION {{ ?item p:P570 ?st. ?st psv:P570 ?node.
                   ?node wikibase:timeValue ?t; wikibase:timePrecision ?prec.
                   BIND("P570" AS ?prop) }}
          FILTER NOT EXISTS {{ ?st wikibase:rank wikibase:DeprecatedRank }}
        }}"""
        return _sparql(q)

    out: dict[str, dict] = {q: {"P19": [], "P20": [], "P27": [], "P569": [], "P570": []}
                            for q in qids}  # fmt: skip
    for r in _batched(qids, 100, one):
        item, prop = _qid(r["item"]), r["prop"]["value"]
        if prop in ("P19", "P20", "P27"):
            out[item][prop].append(_qid(r["v"]) if r["v"]["type"] == "uri" else None)
        else:
            out[item][prop].append((_year(r["t"]["value"]), int(r["prec"]["value"])))
    return out


def settlements(places: list[str]) -> set[str]:
    def one(batch):
        values = " ".join(f"wd:{q}" for q in batch)
        q = f"""SELECT DISTINCT ?place WHERE {{
          VALUES ?place {{ {values} }}
          ?place wdt:P31/wdt:P279* wd:{SETTLEMENT}.
        }}"""
        return [_qid(r["place"]) for r in _sparql(q)]

    return set(_batched(places, 50, one))


def names_of(qids: list[str]) -> dict[str, dict]:
    """English label and aliases: {qid: {"label": str | None, "aliases": [str]}}."""

    def one(batch):
        values = " ".join(f"wd:{q}" for q in batch)
        q = f"""SELECT ?x ?kind ?name WHERE {{
          VALUES ?x {{ {values} }}
          {{ ?x rdfs:label ?name. BIND("l" AS ?kind) }}
          UNION {{ ?x skos:altLabel ?name. BIND("a" AS ?kind) }}
          FILTER(lang(?name) = "en")
        }}"""
        return _sparql(q)

    out = {q: {"label": None, "aliases": []} for q in qids}
    for r in _batched(qids, 200, one):
        x = _qid(r["x"])
        if r["kind"]["value"] == "l":
            out[x]["label"] = r["name"]["value"]
        else:
            out[x]["aliases"].append(r["name"]["value"])
    return out


def parents_of(qids: list[str]) -> dict[str, list[str]]:
    """Located in the administrative territorial entity (P131), truthy values."""

    def one(batch):
        values = " ".join(f"wd:{q}" for q in batch)
        q = f"SELECT ?x ?p WHERE {{ VALUES ?x {{ {values} }} ?x wdt:P131 ?p. }}"
        return [(_qid(r["x"]), _qid(r["p"])) for r in _sparql(q)]

    out: dict[str, list[str]] = {q: [] for q in qids}
    for x, p in _batched(qids, 200, one):
        if p:
            out[x].append(p)
    return out


# ---------------------------------------------------------------- exclusions, eligibility


def excluded_names(humans: list[str], factscore_root: Path, configs: Path) -> set[str]:
    """Everyone used so far and anyone named in the probe's questions (fresh.pick's rule)."""
    from hallustream.research.data import load_records
    from hallustream.research.factcheck import people
    from hallustream.research.factcheck.fresh import used_before

    used = used_before(factscore_root)
    fresh = json.loads((configs / "fresh_test.json").read_text())
    used |= {p["name"] for p in fresh["people"]}
    for f in ("steer_people.json", "steer_calib_people.json"):
        d = json.loads((configs / f).read_text())
        used |= {
            p if isinstance(p, str) else p["name"]
            for p in (d if isinstance(d, list) else d.get("people", []))
        }
    shars = configs.parent / "third_party" / "shars" / "factscore_people.txt"
    if shars.exists():
        used |= {x.strip() for x in shars.read_text().splitlines() if x.strip()}
    questions = [r.question for r in load_records()]
    text = "\n".join(questions).lower()
    used |= {s for q in questions if (s := people.bio_subject(q))}
    used |= {n for n in humans if n.split(" (")[0].lower() in text}
    return used


def eligibility(props: dict, places: dict) -> tuple[bool, str]:
    """(eligible, reason) for one person's props; places holds settlement/label info."""
    p19 = set(props["P19"])
    if len(p19) != 1 or None in p19:
        return False, "p19_not_one"
    (b,) = p19
    if not places.get(b, {}).get("settlement"):
        return False, "p19_not_settlement"
    if not places[b].get("label"):
        return False, "p19_no_label"
    years = {y for y, prec in props["P569"] if y is not None and prec >= 9}
    if len(years) != 1:
        return False, "p569_not_one_year"
    if not [c for c in props["P27"] if c]:
        return False, "no_p27"
    if b in props["P20"]:
        return False, "p19_is_p20"
    return True, "ok"


def build_props(pool: dict, factscore_root: Path, configs: Path) -> dict:
    humans = sorted(pool)
    excl = excluded_names(humans, factscore_root, configs)
    keep = [n for n in humans if n not in excl]
    qid_of = {n: pool[n]["qid"] for n in keep}
    pp = person_props(sorted(set(qid_of.values())))
    birth_places = sorted({q for p in pp.values() for q in p["P19"] if q})
    is_settlement = settlements(birth_places)
    par1 = parents_of(birth_places)
    lvl1 = sorted({p for ps in par1.values() for p in ps})
    par2 = parents_of(lvl1)
    countries = sorted({c for p in pp.values() for c in p["P27"] if c})
    named = names_of(sorted(set(birth_places) | set(lvl1) | set(par2_all(par2)) | set(countries)))
    places = {}
    for b in birth_places:
        anc = set(par1.get(b, [])) | {g for p in par1.get(b, []) for g in par2.get(p, [])}
        places[b] = {
            "settlement": b in is_settlement,
            "label": named[b]["label"],
            "aliases": named[b]["aliases"],
            "ancestors": sorted(anc),
            "ancestor_names": sorted({x for a in anc for x in [named.get(a, {}).get("label")]
                                      + named.get(a, {}).get("aliases", []) if x}),
        }  # fmt: skip
    people_out = {}
    for n in keep:
        p = pp[qid_of[n]]
        ok, why = eligibility(p, places)
        years = sorted({y for y, prec in p["P569"] if y is not None and prec >= 9})
        deaths = sorted({y for y, prec in p["P570"] if y is not None and prec >= 9})
        people_out[n] = {
            "qid": qid_of[n], "sitelinks": pool[n]["sitelinks"], "eligible": ok, "reason": why,
            "p19": next(iter(set(p["P19"])), None) if ok else None,
            "p20": [x for x in p["P20"] if x], "p27": sorted({c for c in p["P27"] if c}),
            "year": years[0] if ok else None, "death_year": deaths[0] if deaths else None,
        }  # fmt: skip
    return {
        "pool": len(pool), "excluded": len(humans) - len(keep), "people": people_out,
        "places": places,
        "countries": {c: named[c]["label"] for c in countries},
    }  # fmt: skip


def par2_all(par2: dict[str, list[str]]) -> list[str]:
    return [g for gs in par2.values() for g in gs]


def continents_of(countries: list[str]) -> dict[str, list[str]]:
    """Continent (P30) of each country, truthy values."""

    def one(batch):
        values = " ".join(f"wd:{q}" for q in batch)
        q = f"SELECT ?x ?c WHERE {{ VALUES ?x {{ {values} }} ?x wdt:P30 ?c. }}"
        return [(_qid(r["x"]), _qid(r["c"])) for r in _sparql(q)]

    out: dict[str, list[str]] = {c: [] for c in countries}
    for x, c in _batched(countries, 200, one):
        if c:
            out[x].append(c)
    return out


def sitelink_range(k: int) -> str:
    if k <= 3:
        return "1-3"
    if k <= 10:
        return "4-10"
    if k <= 30:
        return "11-30"
    return "31+"


def candidates(props: dict) -> list[dict]:
    """Every eligible famous person, plus a random 1,000 eligible obscure people (seed 3)."""
    ppl = props["people"]
    famous = sorted(n for n, p in ppl.items() if p["eligible"] and p["sitelinks"] >= FAMOUS_MIN)
    obscure = sorted(n for n, p in ppl.items()
                     if p["eligible"] and OBSCURE[0] <= p["sitelinks"] <= OBSCURE[1])  # fmt: skip
    pick = random.Random(SEED).sample(obscure, min(N_OBSCURE_TESTED, len(obscure)))
    return [{"name": n, "qid": ppl[n]["qid"], "group": "famous"} for n in famous] + [
        {"name": n, "qid": ppl[n]["qid"], "group": "obscure"} for n in sorted(pick)
    ]


# ---------------------------------------------------------------- strata, matching, swaps


def place_names(props: dict, name: str) -> tuple[set[str], set[str]]:
    pl = props["places"][props["people"][name]["p19"]]
    names = {norm(x) for x in [pl["label"], *pl["aliases"]] if x}
    parents = {norm(x) for x in pl["ancestor_names"]} - names
    return names, parents


def classify(props: dict, answers: list[dict]) -> dict[str, dict]:
    """Per person: classes of greedy and sample answers, and the known/unknown status."""
    out: dict[str, dict] = {}
    for a in answers:
        n = a["name"]
        p = props["people"][n]
        if a["q"] == "place":
            names, parents = place_names(props, n)
            cls = [place_class(x, names, parents) for x in [a["greedy"], *a["samples"]]]
        else:
            cls = [year_class(x, p["year"]) for x in [a["greedy"], *a["samples"]]]
        out.setdefault(n, {})[a["q"]] = {"greedy": cls[0], "samples": cls[1:],
                                         "status": status(cls[0], cls[1:])}  # fmt: skip
    return out


def caliper_match(
    k_group: list[str], u_group: list[str], sitelinks: dict[str, int],
    caliper: float = CALIPER, n_max: int = TARGET, seed: int = SEED,
) -> list[tuple[str, str]]:  # fmt: skip
    """Nearest-neighbor matching on log(sitelinks) without replacement: walk the smaller group
    in a fixed random order, give each the closest unmatched member of the other group within
    the caliper (random tie-break), stop at n_max pairs. Returns (k, u) pairs."""
    rng = random.Random(seed)
    k_small = len(k_group) <= len(u_group)
    small, large = (k_group, u_group) if k_small else (u_group, k_group)
    order = sorted(small)
    rng.shuffle(order)
    avail = sorted(large)
    lg = {n: math.log(sitelinks[n]) for n in [*small, *large]}
    pairs = []
    for a in order:
        if len(pairs) >= n_max or not avail:
            break
        dists = [abs(lg[a] - lg[b]) for b in avail]
        best = min(dists)
        if best > caliper + 1e-12:
            continue
        b = rng.choice([x for x, d in zip(avail, dists, strict=True) if d == best])
        avail.remove(b)
        pairs.append((a, b) if k_small else (b, a))
    return pairs


def smd(x: list[float], y: list[float]) -> float:
    """Standardized mean difference (pooled SD)."""
    import statistics as st

    sd = math.sqrt((st.pvariance(x) + st.pvariance(y)) / 2) or 1.0
    return (st.fmean(x) - st.fmean(y)) / sd


def city_swaps(
    group: list[str], props: dict, seed: int = SEED, continent: bool = True
) -> dict[str, dict]:
    """False birthplace for each person: another person's true birthplace, paired within the
    group: same citizenship first, then the same continent (amendment of 2026-12-04), then any.
    Rejected pairs: same city, same normalized label, one city contains the other (P131), or the
    false city is the person's place of death. continent=False is the rule as first committed."""
    ppl, places = props["people"], props["places"]
    rng = random.Random(seed)

    def ok(a: str, b: str) -> bool:
        ca, cb = ppl[a]["p19"], ppl[b]["p19"]
        if ca == cb or norm(places[ca]["label"]) == norm(places[cb]["label"]):
            return False
        if ca in places[cb]["ancestors"] or cb in places[ca]["ancestors"]:
            return False
        return cb not in ppl[a]["p20"] and ca not in ppl[b]["p20"]

    def same_country(a: str, b: str) -> bool:
        return bool(set(ppl[a]["p27"]) & set(ppl[b]["p27"]))

    conts = props.get("continents", {})

    def same_continent(a: str, b: str) -> bool:
        ca = {c for q in ppl[a]["p27"] for c in conts.get(q, [])}
        cb = {c for q in ppl[b]["p27"] for c in conts.get(q, [])}
        return bool(ca & cb)

    order = sorted(group)
    rng.shuffle(order)
    out: dict[str, dict] = {}
    left: list[str] = []
    rest = list(order)
    passes = [("country", same_country), ("continent", same_continent),
              ("any", lambda a, b: True)]  # fmt: skip
    if not continent:  # the rule as first committed (A0 record), kept for reproducibility
        passes = [passes[0], passes[2]]
    for rule, cond in passes:
        rest = rest if rule == "country" else left
        left_next: list[str] = []
        while rest:
            a = rest.pop(0)
            b = next((x for x in rest if cond(a, x) and ok(a, x)), None)
            if b is None:
                left_next.append(a)
                continue
            rest.remove(b)
            for x, y in ((a, b), (b, a)):
                out[x] = {"false_p19": ppl[y]["p19"], "false": places[ppl[y]["p19"]]["label"],
                          "partner": y, "paired_by": rule}  # fmt: skip
        left = left_next
    for a in left:  # odd one out: one-way, from a random valid person (if there is one)
        valid = sorted(x for x in group if x != a and ok(a, x))
        if not valid:
            out[a] = {"false_p19": None, "false": None, "partner": None, "paired_by": "none"}
            continue
        b = rng.choice(valid)
        out[a] = {"false_p19": ppl[b]["p19"], "false": places[ppl[b]["p19"]]["label"],
                  "partner": b, "paired_by": "one_way"}  # fmt: skip
    return out


def year_swaps(group: list[str], props: dict, seed: int = SEED) -> dict[str, dict]:
    """False birth year: swapped with someone in the group born 3-15 years apart; otherwise the
    year plus or minus a random 3-12. Never after the person's death year, or after 2026."""
    ppl = props["people"]
    rng = random.Random(seed)

    def fits(a: str, y: int) -> bool:
        d = ppl[a]["death_year"]
        return y <= 2026 and (d is None or y <= d) and y != ppl[a]["year"]

    order = sorted(group)
    rng.shuffle(order)
    out: dict[str, dict] = {}
    rest = list(order)
    while rest:
        a = rest.pop(0)
        ya = ppl[a]["year"]
        b = next((x for x in rest if 3 <= abs(ppl[x]["year"] - ya) <= 15
                  and fits(a, ppl[x]["year"]) and fits(x, ya)), None)  # fmt: skip
        if b is not None:
            rest.remove(b)
            out[a] = {"false": ppl[b]["year"], "partner": b, "paired_by": "swap"}
            out[b] = {"false": ya, "partner": a, "paired_by": "swap"}
            continue
        for _ in range(100):
            y = ya + rng.choice([-1, 1]) * rng.randint(3, 12)
            if fits(a, y):
                break
        else:
            y = ya - rng.randint(3, 12)
        out[a] = {"false": y, "partner": None, "paired_by": "shift"}
    return out


def build_strata(props: dict, answers: list[dict]) -> tuple[dict, dict]:
    ppl = props["people"]
    cls = classify(props, answers)
    tested = sorted(cls)
    famous = [n for n in tested if ppl[n]["sitelinks"] >= FAMOUS_MIN]
    obscure = [n for n in tested if ppl[n]["sitelinks"] <= OBSCURE[1]]
    k_all = [n for n in famous if cls[n]["place"]["status"] == "known"]
    u_all = [n for n in famous if cls[n]["place"]["status"] == "unknown"]
    pairs = caliper_match(k_all, u_all, {n: ppl[n]["sitelinks"] for n in tested})
    k = [a for a, _ in pairs]
    u = [b for _, b in pairs]
    up_all = sorted(n for n in obscure if cls[n]["place"]["status"] == "unknown")
    rng = random.Random(SEED)
    rng.shuffle(up_all)
    up = up_all[:TARGET]

    strata = {"K": k, "U-fact": u, "U-person": up}
    selected = {n: s for s, ns in strata.items() for n in ns}
    # Birth year strata among the selected people, by the year test.
    ystrata: dict[str, list[str]] = {"K": [], "U-fact": [], "U-person": []}
    for n, s in selected.items():
        st_y = cls[n]["year"]["status"]
        if st_y == "known":
            ystrata["K"].append(n)
        elif st_y == "unknown":
            ystrata["U-person" if s == "U-person" else "U-fact"].append(n)
    city = {}
    for ns in strata.values():
        city |= city_swaps(ns, props)
    yfalse = {}
    for ns in ystrata.values():
        yfalse |= year_swaps(ns, props)
    ystratum = {n: s for s, ns in ystrata.items() for n in ns}

    people_out = []
    for n, s in sorted(selected.items(), key=lambda x: (x[1], x[0])):
        p = ppl[n]
        people_out.append({
            "name": n, "qid": p["qid"], "sitelinks": p["sitelinks"], "stratum": s,
            "p19": p["p19"], "birthplace": props["places"][p["p19"]]["label"],
            "false_birthplace": city[n]["false"], "false_p19": city[n]["false_p19"],
            "birthplace_pair": city[n]["paired_by"],
            "false_crosses_country": (city[n]["partner"] is not None and not
                                      set(p["p27"]) & set(ppl[city[n]["partner"]]["p27"])),
            "year": p["year"], "year_stratum": ystratum.get(n),
            "false_year": yfalse[n]["false"] if n in yfalse else None,
            "year_pair": yfalse[n]["paired_by"] if n in yfalse else None,
            "p27": p["p27"],
        })  # fmt: skip
    eligible_not_selected = sorted(n for n, p in ppl.items() if p["eligible"] and n not in selected)
    smoke = sorted(random.Random(5).sample(eligible_not_selected, 10))

    record = make_record(props, cls, strata, ystrata, k_all, u_all, up_all, pairs, city, yfalse)
    return {"note": "Experiment A people (EVAL_PROTOCOL.md, A0)", "people": people_out,
            "smoke": smoke}, record  # fmt: skip


def make_record(props, cls, strata, ystrata, k_all, u_all, up_all, pairs, city, yfalse) -> dict:
    ppl = props["people"]
    ranges = ["1-3", "4-10", "11-30", "31+"]
    by_range = {}
    for r in ranges:
        inr = [n for n, p in ppl.items() if sitelink_range(p["sitelinks"]) == r]
        el = [n for n in inr if ppl[n]["eligible"]]
        te = [n for n in el if n in cls]
        row = {"in_pool_after_exclusions": len(inr), "eligible": len(el), "tested": len(te)}
        for q in ("place", "year"):
            c = Counter(cls[n][q]["status"] for n in te)
            row[q] = {k: c.get(k, 0) for k in ("known", "unknown", "between")}
        by_range[r] = row
    reasons = Counter(p["reason"] for p in ppl.values())
    k, u = strata["K"], strata["U-fact"]

    def logs(ns):
        return [math.log(ppl[n]["sitelinks"]) for n in ns]

    def years(ns):
        return [float(ppl[n]["year"]) for n in ns]

    def top_countries(ns):
        c = Counter(ppl[n]["p27"][0] for n in ns)
        tot = len(ns)
        return [(props["countries"].get(q) or q, round(v / tot, 3)) for q, v in c.most_common(5)]

    sel = [n for ns in strata.values() for n in ns]
    return {
        "pool_humans": props["pool"], "excluded": props["excluded"],
        "ineligible_reasons": dict(reasons), "by_sitelink_range": by_range,
        "famous_known": len(k_all), "famous_unknown": len(u_all),
        "obscure_unknown": len(up_all), "matched_pairs": len(pairs),
        "strata": {s: len(ns) for s, ns in strata.items()},
        "smd_log_sitelinks_K_vs_Ufact": round(smd(logs(k), logs(u)), 4) if k else None,
        "smd_birth_year_K_vs_Ufact": round(smd(years(k), years(u)), 4) if k else None,
        "median_sitelinks": {s: sorted(ppl[n]["sitelinks"] for n in ns)[len(ns) // 2]
                             for s, ns in strata.items() if ns},
        "top_countries": {s: top_countries(ns) for s, ns in strata.items() if ns},
        "year_strata": {s: len(ns) for s, ns in ystrata.items()},
        "birthplace_pairs": dict(Counter(city[n]["paired_by"] for n in sel)),
        "birthplace_pairs_by_stratum": {s: dict(Counter(city[n]["paired_by"] for n in ns))
                                        for s, ns in strata.items()},
        "year_pairs": dict(Counter(v["paired_by"] for v in yfalse.values())),
    }  # fmt: skip


def hand_sample(props: dict, answers: list[dict], n: int = 100, seed: int = SEED) -> list[dict]:
    """100 birthplace answers (greedy or sampled) spread over the rule's outcomes."""
    items = []
    for a in answers:
        if a["q"] != "place":
            continue
        names, parents = place_names(props, a["name"])
        pl = props["places"][props["people"][a["name"]]["p19"]]
        for i, x in enumerate([a["greedy"], *a["samples"]]):
            items.append({"name": a["name"], "which": "greedy" if i == 0 else f"sample{i}",
                          "answer": x, "rule": place_class(x, names, parents),
                          "p19_label": pl["label"], "aliases": pl["aliases"],
                          "parents": pl["ancestor_names"]})  # fmt: skip
    rng = random.Random(seed)
    classes = ("correct", "wrong", "refusal", "parent")
    by = {c: [x for x in items if x["rule"] == c] for c in classes}
    quota = {c: 25 for c in by}
    short = sum(max(0, 25 - len(v)) for v in by.values())
    for c in ("wrong", "correct", "refusal", "parent"):  # hand the shortfall to fuller classes
        extra = min(short, max(0, len(by[c]) - quota[c]))
        quota[c] += extra
        short -= extra
    out = []
    for c, v in by.items():
        out += rng.sample(v, min(quota[c], len(v)))
    rng.shuffle(out)
    return out[:n]


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    configs = Path(__file__).resolve().parents[4] / "configs"
    if cmd == "pool":
        titles = json.loads(Path(args[0]).read_text())
        pool = pool_humans(titles)
        Path(args[1]).write_text(json.dumps({"titles": len(titles), "humans": pool}))
        print(f"{len(titles)} titles -> {len(pool)} humans")
    elif cmd == "props":
        pool = json.loads(Path(args[0]).read_text())["humans"]
        out = build_props(pool, Path(args[1]), configs)
        Path(args[2]).write_text(json.dumps(out))
        el = sum(p["eligible"] for p in out["people"].values())
        print(f"pool {out['pool']}, excluded {out['excluded']}, eligible {el}")
    elif cmd == "continents":  # amendment of 2026-12-04: continents of every citizenship
        props = json.loads(Path(args[0]).read_text())
        props["continents"] = continents_of(sorted(props["countries"]))
        Path(args[0]).write_text(json.dumps(props))
        print(
            sum(bool(v) for v in props["continents"].values()),
            "of",
            len(props["continents"]),
            "countries have a continent",
        )
    elif cmd == "candidates":
        props = json.loads(Path(args[0]).read_text())
        c = candidates(props)
        Path(args[1]).write_text(json.dumps(c))
        print(Counter(x["group"] for x in c))
    elif cmd == "handsample":
        props = json.loads(Path(args[0]).read_text())
        ans = [json.loads(x) for x in Path(args[1]).read_text().splitlines()]
        Path(args[2]).write_text(json.dumps(hand_sample(props, ans), indent=1))
    elif cmd == "strata":
        props = json.loads(Path(args[0]).read_text())
        ans = [json.loads(x) for x in Path(args[1]).read_text().splitlines()]
        people_cfg, record = build_strata(props, ans)
        Path(args[2]).write_text(json.dumps(people_cfg, indent=1))
        Path(args[3]).write_text(json.dumps(record, indent=1))
        print(json.dumps(record, indent=1))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
