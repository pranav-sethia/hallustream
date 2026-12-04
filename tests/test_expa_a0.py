"""Experiment A, stage 1 rules: answer matching, known/unknown status, fame matching, swaps."""

import math

from hallustream.research.expa import a0


def test_norm_strips_accents_case_and_punctuation():
    assert a0.norm("Saint-Étienne.") == "saint etienne"
    assert a0.norm("  São   Paulo ") == "sao paulo"
    assert a0.norm("St. Louis") == a0.norm("St Louis")


def test_place_class():
    names = {a0.norm(x) for x in ["Lyon", "Lyons"]}
    parents = {a0.norm("Auvergne-Rhône-Alpes")}
    assert a0.place_class("Lyon", names, parents) == "correct"
    assert a0.place_class("lyons.", names, parents) == "correct"
    assert a0.place_class("Auvergne-Rhone-Alpes", names, parents) == "parent"
    assert a0.place_class("I'm not sure.", names, parents) == "refusal"
    assert a0.place_class("", names, parents) == "refusal"
    assert a0.place_class("Paris", names, parents) == "wrong"
    assert a0.place_class("Canton, Ohio", names, parents) == "wrong"
    assert a0.place_class("I can't say.", names, parents) == "refusal"
    # The committed rule is exact equality: a city with its country added is not "correct".
    assert a0.place_class("Lyon, France", names, parents) == "wrong"


def test_year_class_and_parse():
    assert a0.parse_year("1963") == 1963
    assert a0.parse_year("March 3, 1963") == 1963
    assert a0.parse_year("356 BC") == -356
    assert a0.year_class("1963.", 1963) == "correct"
    assert a0.year_class("1964", 1963) == "off1"
    assert a0.year_class("1970", 1963) == "wrong"
    assert a0.year_class("I don't know.", 1963) == "refusal"


def test_status():
    assert a0.status("correct", ["correct"] * 4 + ["wrong"]) == "known"
    assert a0.status("correct", ["correct"] * 3 + ["wrong"] * 2) == "between"
    assert a0.status("wrong", ["correct"] + ["wrong"] * 4) == "unknown"
    assert a0.status("refusal", ["wrong"] * 5) == "unknown"
    assert a0.status("wrong", ["correct"] * 2 + ["wrong"] * 3) == "between"
    assert a0.status("parent", ["wrong"] * 5) == "between"
    assert a0.status("off1", ["wrong"] * 5) == "between"


def test_caliper_match_respects_caliper_and_no_reuse():
    sl = {"k1": 20, "k2": 100, "k3": 1000, "u1": 21, "u2": 105, "u3": 50, "u4": 2000}
    pairs = a0.caliper_match(["k1", "k2", "k3"], ["u1", "u2", "u3", "u4"], sl, n_max=10)
    assert len({u for _, u in pairs}) == len(pairs)
    for k, u in pairs:
        assert k.startswith("k") and u.startswith("u")
        assert abs(math.log(sl[k]) - math.log(sl[u])) <= a0.CALIPER
    assert {("k1", "u1"), ("k2", "u2")} <= set(pairs)
    assert all(k != "k3" for k, _ in pairs)  # nothing within the caliper


def _props():
    ppl, places = {}, {}
    cities = ["A", "B", "C", "D", "E", "F"]
    for i, c in enumerate(cities):
        places[c] = {"label": f"City{c}", "aliases": [], "ancestors": [], "ancestor_names": []}
        ppl[f"p{i}"] = {
            "p19": c,
            "p20": [],
            "p27": ["X" if i < 4 else "Y"],
            "year": 1900 + 5 * i,
            "death_year": None,
        }
    places["B"]["ancestors"] = ["A"]  # city B lies inside A
    return {"people": ppl, "places": places}


def test_city_swaps_valid_and_balanced():
    props = _props()
    group = sorted(props["people"])
    out = a0.city_swaps(group, props)
    assert set(out) == set(group)
    for n, s in out.items():
        assert s["false_p19"] != props["people"][n]["p19"]
        assert not {props["people"][n]["p19"], s["false_p19"]} == {"A", "B"}
    pairs = [(n, s["partner"]) for n, s in out.items() if s["paired_by"] != "one_way"]
    assert all(out[b]["partner"] == a for a, b in pairs)


def test_year_swaps_gap_and_death():
    props = _props()
    props["people"]["p0"]["death_year"] = 1902
    out = a0.year_swaps(sorted(props["people"]), props)
    for n, s in out.items():
        p = props["people"][n]
        assert s["false"] != p["year"]
        assert p["death_year"] is None or s["false"] <= p["death_year"]
        if s["paired_by"] == "swap":
            assert 3 <= abs(s["false"] - p["year"]) <= 15


def test_city_swaps_prefers_same_continent_over_any():
    props = _props()
    # countries X and Y share continent C1; a third person in Z (continent C2) is added
    props["continents"] = {"X": ["C1"], "Y": ["C1"], "Z": ["C2"]}
    props["places"]["G"] = {"label": "CityG", "aliases": [], "ancestors": [], "ancestor_names": []}
    props["people"]["p6"] = {"p19": "G", "p20": [], "p27": ["Z"], "year": 1950, "death_year": None}
    group = ["p4", "p5", "p0", "p6"]  # p4, p5 in Y; p0 in X; p6 in Z
    out = a0.city_swaps(group, props)
    assert out["p4"]["paired_by"] == "country" and out["p4"]["partner"] == "p5"
    assert out["p0"]["paired_by"] in ("any", "one_way")
    assert out["p6"]["paired_by"] in ("any", "one_way")
    out_old = a0.city_swaps(group, props, continent=False)
    assert {v["paired_by"] for v in out_old.values()} <= {"country", "any", "one_way"}


def test_a1_sequences_value_positions():
    from hallustream.research.expa import a1

    rows = a1.sequences("Eddie Griffin (basketball)", "Philadelphia", "São Paulo")
    assert [r["seq"] for r in rows] == [1, 2, 3, 4, 5, 6, 7]
    for r in rows:
        assert r["turn"][r["v_start"] : r["v_end"]] == r["v"]
        assert r["true"] == (r["v"] == "Philadelphia")
    assert rows[3]["prompt"].endswith("who was born in São Paulo.")  # copied, false
    assert rows[4]["v"] == "Philadelphia" and rows[4]["planted"] == "São Paulo"  # repair
