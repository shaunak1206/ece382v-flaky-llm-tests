#!/usr/bin/env python3
"""Where the two studies' code under test can be nondeterministic: a static scan of the files every model was asked to
test (library study: build_testpilot_context.MODULES, the same files the plain prompt pastes; known flaky code study:
matched/targets.json for the 41 main projects). For each file set it counts the projects whose target code calls
  randomness: random.*, numpy.random.*, torch.rand*/randn*/randint/manual_seed users, secrets, uuid4, without a seed
              argument in the same call (seeded generator constructors such as random.Random(0) do not count)
  clock:      time.time/monotonic/perf_counter, datetime.now/utcnow/today, date.today
  concurrency: threading, multiprocessing, concurrent.futures, asyncio
  hash order: hash(), id(), iteration over a set
and, per project, whether any non test module imports the numeric stack (numpy, scipy, torch, pandas, sklearn,
tensorflow), and how many developer test functions the repository has.
Writes results/code_nondeterminism.json. Run from the repository root; needs subjects/ and matched_src/ (gitignored,
rebuilt by scripts/fetch_subject.sh and by cloning each project at its commit).
"""
import ast, glob, json, os, re, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/scripts")

RAND_MOD = {"random", "secrets"}
RAND_ATTR = {"random", "randint", "choice", "choices", "shuffle", "sample", "uniform", "gauss", "randrange", "rand",
             "randn", "normal", "permutation", "randperm", "multinomial", "bernoulli", "binomial", "poisson", "uuid4",
             "token_hex", "token_bytes", "getrandbits", "exponential", "beta", "gamma", "integers", "standard_normal"}
CLOCK = {("time", "time"), ("time", "monotonic"), ("time", "perf_counter"), ("time", "time_ns"), ("datetime", "now"),
         ("datetime", "utcnow"), ("datetime", "today"), ("date", "today"), ("time", "localtime"), ("time", "gmtime")}
CONC = {"threading", "multiprocessing", "concurrent", "asyncio", "_thread"}


def dotted(n):
    out = []
    while isinstance(n, ast.Attribute):
        out.append(n.attr); n = n.value
    if isinstance(n, ast.Name): out.append(n.id)
    return list(reversed(out))


def scan(path):
    f = {"randomness": 0, "clock": 0, "concurrency": 0, "hash_order": 0}
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except SyntaxError:
        return f
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m.split(".")[0] in CONC for m in mods): f["concurrency"] += 1
        if isinstance(node, ast.Call):
            d = dotted(node.func)
            if not d: continue
            if d[-1] in RAND_ATTR and (len(d) == 1 or any(x in ("random", "np", "numpy", "torch", "secrets", "uuid", "rng", "rs") for x in d[:-1])):
                f["randomness"] += 1
            if len(d) >= 2 and (d[-2], d[-1]) in CLOCK: f["clock"] += 1
            if d == ["hash"] or d == ["id"]: f["hash_order"] += 1
        if isinstance(node, ast.For) and isinstance(node.iter, (ast.Set, ast.SetComp)): f["hash_order"] += 1
    return f


NUMERIC = re.compile(r"^\s*(import|from)\s+(numpy|scipy|torch|pandas|sklearn|tensorflow)\b", re.M)


def numeric_stack(root):
    for f in glob.glob(root + "/**/*.py", recursive=True):
        if "/test" in f: continue
        try:
            if NUMERIC.search(open(f, errors="replace").read()): return True
        except OSError:
            pass
    return False


def dev_tests(root):
    n = 0
    for f in glob.glob(root + "/**/*.py", recursive=True):
        b = os.path.basename(f)
        if b.startswith("test") or b.endswith("_test.py"):
            n += len(re.findall(r"^\s*(?:async\s+)?def test", open(f, errors="replace").read(), re.M))
    return n


def main():
    from build_testpilot_context import MODULES
    lib, roots = {}, {}
    for name, (sub, rels) in MODULES.items():
        roots[name] = f"{ROOT}/subjects/{sub}"
        files = []
        for rel in rels:
            p = f"{ROOT}/subjects/{sub}/{rel}"
            files += [p] if os.path.isfile(p) else [os.path.join(dp, x) for dp, _, fs in os.walk(p) for x in fs if x.endswith(".py")]
        lib[name] = files
    T = json.load(open(f"{ROOT}/matched/targets.json"))
    main_projects = open(f"{ROOT}/results/gruber/matched_projects.txt").read().split()
    kf = {p: [f"{ROOT}/matched_src/{p}/{f}" for f in T[p]["files"]] for p in main_projects}
    roots.update({p: f"{ROOT}/matched_src/{p}" for p in main_projects})
    out = {}
    for study, sets in (("library", lib), ("known_flaky", kf)):
        per = {}
        for p, files in sets.items():
            agg = {"randomness": 0, "clock": 0, "concurrency": 0, "hash_order": 0, "files": 0, "lines": 0}
            for fp in files:
                if not os.path.isfile(fp): continue
                agg["files"] += 1; agg["lines"] += sum(1 for _ in open(fp, encoding="utf-8", errors="replace"))
                for k, v in scan(fp).items(): agg[k] += v
            agg["numeric_stack"] = numeric_stack(roots[p]); agg["dev_test_functions"] = dev_tests(roots[p])
            per[p] = agg
        out[study] = {"projects": per, "with": {k: sum(1 for v in per.values() if v[k]) for k in ("randomness", "clock", "concurrency", "hash_order")},
                      "n": len(per), "numeric_stack": sum(v["numeric_stack"] for v in per.values()),
                      "median_dev_test_functions": statistics.median(v["dev_test_functions"] for v in per.values())}
        print(study, out[study]["n"], out[study]["with"], "numeric", out[study]["numeric_stack"], "median tests", out[study]["median_dev_test_functions"])
    json.dump(out, open(f"{ROOT}/results/code_nondeterminism.json", "w"), indent=1)


if __name__ == "__main__":
    main()
