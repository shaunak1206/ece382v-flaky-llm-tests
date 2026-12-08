#!/usr/bin/env python3
"""Tests to leave out of the strict mutation score: every test of a measured suite that failed at least once in its
200 runs (kept or removed). Writes results/strict_drop_<set>.json, {project: {suite id: [test ids]}}, for
e2_quality.py --drop. Sets: main (held out samples 1-2 plain, guard v3, and their M1/M2 copies; 41 projects) and od
(order dependent arm, plain and M1/M2 copies).

  python scripts/strict_drop.py
"""
import collections, glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {"main": (["quality_guard3cl", "quality_guard3gpt", "quality_fixtures"], ["matched_heldout", "matched_guard3cl", "matched_guard3gpt"]),
        "od": (["quality_od", "quality_fixtures_od"], ["matched_od"])}

for name, (qdirs, rdirs) in SETS.items():
    want = collections.defaultdict(set)
    for q in qdirs:
        for f in glob.glob(f"{ROOT}/results/{q}/*.json"):
            j = json.load(open(f)); want[j["project"]] |= set(j["suites"])
    out = {}
    for r in rdirs:
        for f in glob.glob(f"{ROOT}/results/{r}/*.json"):
            j = json.load(open(f)); p = j["project"]
            for sid, s in j.get("suites", {}).items():
                if sid not in want[p]: continue
                bad = sorted(t for t, v in s.get("tests", {}).items() if v.get("fail", 0) + v.get("error", 0) > 0 and v.get("pass", 0) > 0)
                if bad: out.setdefault(p, {})[sid] = bad
    json.dump(out, open(f"{ROOT}/results/strict_drop_{name}.json", "w"), indent=1)
    print(name, len(out), "projects", sum(len(v) for v in out.values()), "suites", sum(len(x) for v in out.values() for x in v.values()), "tests")
