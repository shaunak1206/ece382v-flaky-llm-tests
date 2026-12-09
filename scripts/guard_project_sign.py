"""Guard-prompt sign test over projects for the Claude models (flaky files of both models summed per project),
so each project counts once, as in the fixture tests. Reads results/report3_numbers.json (guard3)."""
import collections
import json
import os

from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
g = json.load(open(f"{ROOT}/results/report3_numbers.json"))["guard3"]
dev = set(open(f"{ROOT}/results/gruber/matched_projects.txt").read().split()[:17]) | {"jmcm", "pypfm", "torch-gpt-2"}
plain, guard = collections.Counter(), collections.Counter()
for m in ("sonnet", "haiku"):
    for p, (files, _) in g[f"{m}_plain"]["by_project"].items():
        plain[p] += files
    for p, (files, _) in g[f"{m}_guard3"]["by_project"].items():
        guard[p] += files
projects = set(plain) | set(guard)
better = sorted(p for p in projects if plain[p] > guard[p])
worse = sorted(p for p in projects if plain[p] < guard[p])
out = {"flaky files plain": sum(plain.values()), "flaky files guard": sum(guard.values()),
       "projects better": better, "projects worse": worse,
       "development projects among better": sorted(set(better) & dev),
       "sign p": round(binomtest(len(better), len(better) + len(worse)).pvalue, 4)}
json.dump(out, open(f"{ROOT}/results/guard_project_sign.json", "w"), indent=1)
print(json.dumps(out, indent=1))
