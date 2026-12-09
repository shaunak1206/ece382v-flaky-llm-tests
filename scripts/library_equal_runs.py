"""Library study: expected number of generated ever-passing tests that would flip under the developer tests' run
budget. Generated files ran 300 both / 150 tz / 150 stress-ng runs, developer tests 100 / 50 / 50, so we draw a third
of each mode's runs without replacement (hypergeometric) and sum, per flipping test, the chance that the draw holds
both a pass and a failure. Writes results/library_equal_runs.json."""
import collections, glob, json, os, sys
from math import comb
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_scale as a

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def p_flip(modes):
    no_fail = no_pass = 1.0
    for n, f in modes:
        k = n // 3
        no_fail *= comb(n - f, k) / comb(n, k) if n - f >= k else 0.0
        no_pass *= comb(f, k) / comb(n, k) if f >= k else 0.0
    return 1 - no_fail - no_pass


ever = flips = 0; expected = 0.0
for cond in a.LABEL:
    if cond in ("human", "llm_tests"):  # developer tests and the agent condition (outside the scenario)
        continue
    for f in sorted(glob.glob(f"{ROOT}/results/runs_scale/{cond}/*.both.json")):
        proj = os.path.basename(f).split(".")[0]; per = collections.defaultdict(list)
        for m in ("both", "tz", "stressng"):
            p = f"{ROOT}/results/runs_scale/{cond}/{proj}.{m}.json"
            if not os.path.exists(p):
                continue
            for tid, v in json.load(open(p))["tests"].items():
                if a.pseudo(tid):
                    continue
                c = v["counts"]; fl = c.get("fail", 0) + c.get("error", 0)
                per[tid].append((c.get("pass", 0) + fl, fl))
        for modes in per.values():
            if sum(n - fl for n, fl in modes):
                ever += 1
                if sum(fl for _, fl in modes):
                    flips += 1; expected += p_flip(modes)
e = round(expected)
out = {"generated ever-passing": ever, "generated flips in 600 runs": flips,
       "expected flips in 200 runs": round(expected, 2),
       "fisher p, rounded expected vs 5 of 5429 developer": round(float(fisher_exact([[e, ever - e], [5, 5429 - 5]]).pvalue), 3)}
_or = odds_ratio([[e, ever - e], [5, 5429 - 5]])  # conditional MLE with exact interval, as in review_stats odds ratios
out["odds ratio, rounded expected vs developer"] = round(float(_or.statistic), 2)
out["odds ratio ci"] = [round(float(x), 2) for x in _or.confidence_interval()]
json.dump(out, open(f"{ROOT}/results/library_equal_runs.json", "w"), indent=1)
print(out)
