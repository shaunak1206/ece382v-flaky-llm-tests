#!/usr/bin/env python3
"""Numbers of the final report that come from the December 2026 runs (logs/runs_final.txt), in one place.

  diagnosis   every kept flaky held out and order dependent arm test, by its rule category (rule_categories.py),
              and whether it still flips when odd runs do not reset the generators (results/final_noreseed/, mode
              noreseed) and when every test runs in its own process (results/final_forked/, mode forked)
  fixtures    suites with a kept flaky test (kept flaky tests) plain, M2, M2+, and with the cleaner patch, on the
              same suites (results/matched_heldout, matched_od, final_fixtures), and the stable tests M2+ breaks
  clock       docci suites with a frozen or ticking clock (results/final_clock/) against the same suites plain,
              with a one sided 95% Poisson upper bound on the failure rate when nothing fails
  strict      pooled mutation score over the tests that never failed in their 200 runs (results/quality_strict/)

Writes results/final_numbers.json and prints it.
  python scripts/final_numbers.py
"""
import collections, csv, glob, json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import rule_categories as rc  # noqa: E402


def load_dir(d):
    out = {}
    for f in glob.glob(f"{ROOT}/results/{d}/*.json"):
        j = json.load(open(f))
        if "suites" in j:
            out.setdefault(j["project"], {}).update(j["suites"])
    return out


def name(test_id):
    return test_id.split("::")[-1]


def kept_flaky(s):
    """Kept tests (passed run 0) and the kept flaky ones, by test function name."""
    first = set(s.get("first_run_failed") or [])
    kept = {name(t): v for t, v in s.get("tests", {}).items() if t not in first}
    return kept, {t for t, v in kept.items() if v["kind"] == "flaky"}


def base(sid, suffix):
    m, p, k = sid.split("_")
    return f"{m}_{p[:-len(suffix)] if suffix and p.endswith(suffix) else p}_{k}"


def categories():
    diag = {}
    for f in glob.glob(f"{ROOT}/results/od_diagnose*/*.json"):
        j = json.load(open(f))
        for t in j.get("tests", []):
            diag[(j["project"], t["suite"], t["test"])] = t["verdict"]
    cats = {}
    for r in csv.DictReader(open(f"{ROOT}/results/flaky_tests.csv")):
        if r["kept"] != "True" or r["arm"] not in ("held out", "order dependent arm", "od"):
            continue
        k = (r["project"], r["suite"], name(r["test_id"]))
        cats[k] = (r["arm"], r["model"], rc.rule(r["project"], diag.get(k, ""), r["fails_file_order"], r["polluter_confirmed"]))
    return cats


def diagnosis(cats):
    out = {}
    for mode in ("noreseed", "forked"):
        res = load_dir(f"final_{mode}")
        c = collections.defaultdict(collections.Counter)
        for (p, sid, t), (arm, model, cat) in cats.items():
            s = res.get(p, {}).get(sid)
            if not s or not s.get("tests"):
                c[cat]["not run"] += 1
                continue
            kept, fl = kept_flaky(s)
            if t not in kept:
                v = {name(x): y for x, y in s["tests"].items()}.get(t)
                c[cat]["fails run 0" if v else "missing"] += 1
            else:
                c[cat]["still flaky" if t in fl else "stable"] += 1
        out[mode] = {k: dict(v) for k, v in sorted(c.items())}
    return out


def suite_counts(res, sids):
    n_s, n_t = 0, 0
    for p, sid in sids:
        s = res.get(p, {}).get(sid)
        if not s:
            continue
        _, fl = kept_flaky(s)
        n_s += bool(fl)
        n_t += len(fl)
    return n_s, n_t


def fixtures():
    plain = load_dir("matched_heldout")
    plain_od = load_dir("matched_od")
    new = load_dir("final_fixtures")
    out = {}
    for arm, src, fs in (("held out", plain, "flaky_suites_heldout.json"), ("od", plain_od, "flaky_suites_od.json")):
        suites = [(p, sid) for p, ss in json.load(open(f"{ROOT}/results/{fs}")).items() for sid in ss]
        g = collections.defaultdict(dict)
        for model in ("sonnet", "haiku", "gpt54mini", "gpt41mini"):
            ms = [(p, s) for p, s in suites if s.startswith(model + "_")]
            iso = [(p, s.replace("_heldout_", "_heldoutiso_").replace("_plain_", "_plainiso_")) for p, s in ms]
            plus = [(p, s.replace("_heldout_", "_heldoutisoplus_").replace("_plain_", "_plainisoplus_")) for p, s in ms]
            g[model] = {"suites": len(ms), "plain": suite_counts(src, ms), "M2": suite_counts(src, iso),
                        "M2+": suite_counts(new, plus),
                        "M2+ measured": sum(1 for p, s in plus if new.get(p, {}).get(s))}
        out[arm] = dict(g)
    # cleaner patch: victims with a confirmed polluter and a cleaner
    cl = []
    for p, ss in json.load(open(f"{ROOT}/results/final_suites_clean.json")).items():
        for sid in ss:
            b = base(sid, "clean")
            src = plain if "_heldout" in b else plain_od
            _, fl0 = kept_flaky(src.get(p, {}).get(b, {"tests": {}}))
            iso = src.get(p, {}).get(b.replace("_heldout_", "_heldoutiso_").replace("_plain_", "_plainiso_"))
            fl2 = kept_flaky(iso)[1] if iso else None
            s = new.get(p, {}).get(sid)
            fl3 = kept_flaky(s)[1] if s else None
            cj = f"{ROOT}/matched/{p}/{sid}/cleaners.json"
            victims = list(json.load(open(cj))) if os.path.exists(cj) else []
            victims = [name(v) for v in victims]
            cl.append({"project": p, "suite": sid, "victims": len(victims),
                       "flaky plain": len([v for v in victims if v in fl0]),
                       "flaky M2": None if fl2 is None else len([v for v in victims if v in fl2]),
                       "flaky clean": None if fl3 is None else len([v for v in victims if v in fl3])})
    out["cleaner"] = cl
    # stable tests that M2+ breaks: kept and never failed plain, fail every run with M2+
    brk, stable = 0, 0
    for p, ss in json.load(open(f"{ROOT}/results/final_suites_breakage.json")).items():
        for sid in ss:
            s = new.get(p, {}).get(sid)
            b = plain.get(p, {}).get(base(sid, "isoplus"))
            if not s or not b:
                continue
            kept, _ = kept_flaky(b)
            plus = {name(t): v for t, v in s["tests"].items()}
            for t, v in kept.items():
                if v["kind"] != "stable":
                    continue
                stable += 1
                w = plus.get(t)
                if w and w["pass"] == 0:
                    brk += 1
    out["M2+ breakage"] = {"stable kept tests": stable, "broken": brk}
    return out


def clock():
    res = load_dir("final_clock").get("docci", {})
    plain = load_dir("matched_heldout").get("docci", {})
    out = {}
    for mode in ("frozen", "tick"):
        sids = [s for s in res if f"heldout{mode}_" in s]
        n_s = n_t = fails = runs = 0
        base_s = base_t = 0
        for sid in sids:
            kept, fl = kept_flaky(res[sid])
            n_s += bool(fl); n_t += len(fl)
            for v in kept.values():
                fails += v["fail"] + v["error"]; runs += v["pass"] + v["fail"] + v["error"]
            _, fl0 = kept_flaky(plain.get(base(sid, mode), {"tests": {}}))
            base_s += bool(fl0); base_t += len(fl0)
        out[mode] = {"suites": len(sids), "plain suites w flaky": base_s, "plain flaky tests": base_t,
                     "suites w flaky": n_s, "flaky tests": n_t, "test runs": runs, "failures": fails,
                     "upper95 failure rate": (3.0 / runs if runs and not fails else None)}
    return out


def strict():
    out = {}
    for d in ("quality_strict",):
        rows = collections.defaultdict(lambda: [0, 0, 0])
        for f in glob.glob(f"{ROOT}/results/{d}/*.json"):
            j = json.load(open(f))
            for sid, s in j.get("suites", {}).items():
                m, p, k = sid.split("_")
                rows[(m, p)][0] += s.get("killed", 0)
                rows[(m, p)][1] += s.get("mutants", 0)
                rows[(m, p)][2] += 1
        out[d] = {f"{m} {p}": {"suites": n, "mutation": round(100 * k / t, 1) if t else None}
                  for (m, p), (k, t, n) in sorted(rows.items())}
    return out


def main():
    cats = categories()
    out = {"categories": dict(collections.Counter(c for _, _, c in cats.values())),
           "diagnosis": diagnosis(cats), "fixtures": fixtures(), "clock": clock(), "strict": strict()}
    json.dump(out, open(f"{ROOT}/results/final_numbers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
