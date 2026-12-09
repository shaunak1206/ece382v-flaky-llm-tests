"""Sensitivity check for the root-cause rule: kept flaky tests labeled "randomness unseeded" that fail in every run
of the forked mode (each test in its own process) but never in a file-order run need state that another test sets
(brittle order-dependent tests). Counts them per arm and reruns the three arm order-dependence comparisons of
final_numbers.arm_order_dependence with them counted as order dependent. Writes results/brittle_sensitivity.json."""
import collections, csv, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import final_numbers as fn
from scipy.stats import fisher_exact

ROOT = fn.ROOT
cats = fn.categories()
forked = fn.load_dir("final_forked")
flaky = {(r["project"], r["suite"], r["test_id"].split("::")[-1]): r for r in csv.DictReader(open(f"{ROOT}/results/flaky_tests.csv"))}
brittle = []
for (p, sid, t), (arm, m, c) in cats.items():
    if c != "randomness unseeded":
        continue
    s = forked.get(p, {}).get(sid)
    if not s or not s.get("tests"):
        continue
    kind = {fn.name(x): y for x, y in s["tests"].items()}.get(t, {}).get("kind")
    r = flaky.get((p, sid, t), {})
    if kind == "always-fail" and str(r.get("fails_file_order")) == "0":
        brittle.append((arm, p, sid, t))
B = {(p, s, t) for _, p, s, t in brittle}
files, projs4, tests = collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
for (p, s, t), (arm, m, c) in cats.items():
    if c != "test order dependency" and (p, s, t) not in B:
        continue
    a = "held out" if arm == "held out" else "arm"
    tests[a] += 1; files[a].add((p, s))
    if int(s.split("_")[-1]) <= 4: projs4[a].add(p)
fx = lambda a, na, b, nb: round(float(fisher_exact([[a, na - a], [b, nb - b]]).pvalue), 3)
out = {"brittle tests": collections.Counter(a for a, *_ in brittle), "list": brittle,
       "tests": dict(tests), "files": {k: len(v) for k, v in files.items()},
       "projects samples 1-4": {k: len(v) for k, v in projs4.items()},
       "fisher p tests": fx(tests["arm"], 7852, tests["held out"], 22015),
       "fisher p files": fx(len(files["arm"]), 422, len(files["held out"]), 1281),
       "fisher p projects samples 1-4": fx(len(projs4["arm"]), 27, len(projs4["held out"]), 41)}
json.dump(out, open(f"{ROOT}/results/brittle_sensitivity.json", "w"), indent=1, default=list)
print(json.dumps(out, indent=1, default=list))
