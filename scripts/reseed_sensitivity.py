"""Sensitivity of the M1 and guard-prompt sign tests over projects to the reseeding artifacts (RQ2): held-out kept
flaky tests that never fail in file order and stop flipping when pytest-randomly does not reseed generators. Each
artifact file holds one kept flaky test, so removing it lowers that project's plain flaky-file count by one.
Reads results/report3_numbers.json; writes results/reseed_sensitivity.json."""
import collections
import json
import os

from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(f"{ROOT}/results/report3_numbers.json"))
# (project, model, sample): failures in 200 plain runs, all shuffled (results/final_noreseed, results/flaky_tests.csv)
CLEAR = [("pelicun", "sonnet", 8), ("scikit-procrustes", "haiku", 2), ("setigen", "haiku", 4)]  # 8, 19, 9 failures
POSSIBLE = [("pelicun", "haiku", 2)]  # 1 failure


def sign(before, after):
    projects = set(before) | set(after)
    lower = sum(before[p] > after[p] for p in projects)
    higher = sum(before[p] < after[p] for p in projects)
    return {"lower": lower, "higher": higher, "sign p": round(binomtest(lower, lower + higher).pvalue, 4)}


def m1(drop):
    plain, seed = collections.Counter(), collections.Counter()
    for m in ("sonnet", "haiku", "gpt54mini", "gpt41mini"):
        for p, (files, _) in r["heldout"][f"{m}_heldout"]["by_project"].items():
            plain[p] += files
        for p, (files, _) in r["heldout"][f"{m}_heldoutseed"]["by_project"].items():
            seed[p] += files
    for p, _, _ in drop:
        plain[p] -= 1
    return sign(plain, seed)


def guard(drop):
    plain, g3 = collections.Counter(), collections.Counter()
    for m in ("sonnet", "haiku"):
        for p, (files, _) in r["guard3"][f"{m}_plain"]["by_project"].items():
            plain[p] += files
        for p, (files, _) in r["guard3"][f"{m}_guard3"]["by_project"].items():
            g3[p] += files
    for p, _, s in drop:
        if s in (1, 2):  # the guard comparison uses held-out samples 1 and 2
            plain[p] -= 1
    return sign(plain, g3)


out = {"M1": {"all": m1([]), "without clear artifacts": m1(CLEAR), "without all four": m1(CLEAR + POSSIBLE)},
       "guard prompt, Claude models": {"all": guard([]), "without clear artifacts": guard(CLEAR),
                                       "without all four": guard(CLEAR + POSSIBLE)}}
json.dump(out, open(f"{ROOT}/results/reseed_sensitivity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
