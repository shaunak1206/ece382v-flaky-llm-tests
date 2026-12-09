#!/usr/bin/env python3
"""Root cause categories assigned by a fixed rule from the diagnosis, for flaky tests without human labels yet.

Rule, in order: (1) project overrides for mechanisms found by hand in the code (kevinarpe-rambutan3: unstable object
hash; docci: time; kindle-maker: other, folder collision; pelicun, scikit-procrustes, setigen: randomness reseeded by
pytest-randomly); (2) the polluter search verdict: a polluter found ->
test order dependency (randomness if a 10 run rerun did not confirm it), fails alone only with a varied hash seed -> randomness (salted hash), fails alone ->
randomness (unseeded generator); (3) never failed in the search -> test order dependency if it never failed in file
order in its 200 runs, else randomness (unseeded generator).
Validated against Manas's labels of the 78 records of labels.json (where the diagnosis exists), then applied to the
kept flaky held out tests. Writes results/rule_categories.json.

  python scripts/rule_categories.py
"""
import collections, csv, glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kappa import norm, kappa

OVERRIDE = {"kevinarpe-rambutan3": "unstable object hash", "docci": "time", "kindle-maker": "other",
            # shuffled runs reseed NumPy before each test, so seeds the suite sets elsewhere stop applying (read in code)
            "pelicun": "randomness unseeded", "scikit-procrustes": "randomness unseeded", "setigen": "randomness unseeded"}


_FIXED = None
MIN_PLAIN = 5  # a test failing 5 of 200 plain runs passes 200 more by chance with probability 0.975^200 < 0.01


def fixed_hash_failures(project, suite, test):
    """Failures of a test in the 200-run fixed hash seed rerun (results/final_fixedhash/, matched_run.py --mode
    fixedhash), or None if it was not rerun. Only suites with a salted hash verdict were rerun."""
    global _FIXED
    if _FIXED is None:
        _FIXED = {}
        for f in glob.glob(f"{ROOT}/results/final_fixedhash/*.json"):
            j = json.load(open(f))
            for sid, s in j.get("suites", {}).items():
                for t, v in s.get("tests", {}).items():
                    _FIXED[(j["project"], sid, t.split("::")[-1])] = v["fail"] + v["error"]
    return _FIXED.get((project, suite, test))


def rule(project, verdict, fails_file_order, confirmed="", fixed_fails=None, plain_fails=None):
    if project in OVERRIDE: return OVERRIDE[project]
    if verdict == "od": return "randomness unseeded" if str(confirmed) == "False" else "test order dependency"
    # salted hash only if the test also stops failing when every run uses one hash seed (checked for held-out tests),
    # and failed at least MIN_PLAIN times in its 200 plain runs, so that 0 of 200 fixed-seed runs is unlikely by chance
    if verdict == "nod-hash":
        rare = plain_fails is not None and int(plain_fails) < MIN_PLAIN
        return "randomness unseeded" if fixed_fails or rare else "randomness salted hash"
    if verdict == "nod": return "randomness unseeded"
    return "test order dependency" if str(fails_file_order) == "0" else "randomness unseeded"


def main():
    diag = {}
    for f in glob.glob(f"{ROOT}/results/od_diagnose*/*.json"):
        j = json.load(open(f))
        for t in j.get("tests", []): diag[(j["project"], t["suite"], t["test"])] = t["verdict"]
    fl = {(r["project"], r["suite"], r["test_id"].split("::")[-1]): r for r in csv.DictReader(open(f"{ROOT}/results/flaky_tests.csv"))}
    pairs, own, own_full = [], [], []
    for r in json.load(open(f"{ROOT}/results/root_causes/labels.json")):
        k = (r["project"], r["suite"], r["test"])
        if k not in diag: continue
        sub = r.get("subcategory", "") or ""
        first = norm(r["category"] + " " + sub if "hash" in sub else r["category"])
        pairs.append((first, norm(rule(r["project"], diag[k], (fl.get(k) or {}).get("fails_file_order", "")))))
        if r["project"] not in OVERRIDE:  # the rule itself, not a hand-read project mechanism
            f = fl.get(k) or {}
            own.append((first, pairs[-1][1]))
            own_full.append((first, norm(rule(r["project"], diag[k], f.get("fails_file_order", ""), f.get("polluter_confirmed", ""),
                                               fixed_hash_failures(*k), f.get("failures")))))
    kv, agree = kappa(pairs)
    held = collections.defaultdict(collections.Counter)
    for k, r in fl.items():
        if r["arm"] != "held out" or r["kept"] != "True": continue
        held[r["model"]][rule(r["project"], diag.get(k, ""), r["fails_file_order"], r["polluter_confirmed"],
                              fixed_hash_failures(*k), r["failures"])] += 1
    out = {"validation": {"records": len(pairs), "kappa": kv, "agreement": agree,
                          "disagreements": collections.Counter(f"{a} -> {b}" for a, b in pairs if a != b)},
           "validation outside hand-read projects": {"records": len(own), "kappa": kappa(own)[0], "agreement": kappa(own)[1],
                                                     "kappa with confirmation and fixed-seed steps": kappa(own_full)[0]},
           "held_out_kept": {m: dict(c) for m, c in held.items()}}
    json.dump(out, open(f"{ROOT}/results/rule_categories.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
