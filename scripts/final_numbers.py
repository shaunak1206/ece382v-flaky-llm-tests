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
import collections, csv, glob, json, os, sys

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
        cats[k] = (r["arm"], r["model"], rc.rule(r["project"], diag.get(k, ""), r["fails_file_order"], r["polluter_confirmed"],
                                                rc.fixed_hash_failures(*k), r["failures"]))
    return cats


FLAKY = {(r["project"], r["suite"], r["test_id"].split("::")[-1]): r
         for r in csv.DictReader(open(f"{ROOT}/results/flaky_tests.csv"))}


def diagnosis(cats):
    out = {}
    for mode in ("noreseed", "forked", "fixedhash"):
        res = load_dir(f"final_{mode}")
        c = collections.defaultdict(collections.Counter)
        for (p, sid, t), (arm, model, cat) in cats.items():
            cat = f"{arm}: {cat}"
            s = res.get(p, {}).get(sid)
            if not s or not s.get("tests"):
                c[cat]["not run"] += 1
                continue
            kept, fl = kept_flaky(s)
            # over all 200 runs, run 0 included: does the test still flip (Table 3's Forked and Noreseed columns)
            kind = {name(x): y for x, y in s["tests"].items()}.get(t, {}).get("kind")
            c[cat][f"any run: {kind or 'missing'}"] += 1
            if t not in kept:
                v = {name(x): y for x, y in s["tests"].items()}.get(t)
                c[cat]["fails run 0" if v else "missing"] += 1
            else:
                c[cat]["still flaky" if t in fl else "stable"] += 1
                if mode == "noreseed" and t not in fl and cat.endswith("randomness unseeded"):
                    # split the tests that stop without reseeding: failing only in shuffled (reseeded) runs points
                    # to pytest-randomly's reseeding; failing also in unreseeded file-order runs points to chance
                    r = FLAKY.get((p, sid, t), {})
                    c[cat]["stable, failed only shuffled" if str(r.get("fails_file_order")) == "0"
                           else "stable, failed also in file order"] += 1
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
    """The plain docci held out tests that flip, run with a frozen clock and with a clock that ticks 2 s per read
    (results/final_clock/): failures of the same tests in the same 200 runs."""
    res = load_dir("final_clock").get("docci", {})
    plain = load_dir("matched_heldout").get("docci", {})
    out = {}
    for mode in ("frozen", "tick"):
        n = pf = pr = mf = mr = always = 0
        for sid, s in res.items():
            if f"heldout{mode}_" not in sid:
                continue
            b = plain[base(sid, mode)]
            _, fl0 = kept_flaky(b)
            bn = {name(t): v for t, v in b["tests"].items()}
            mn = {name(t): v for t, v in s["tests"].items()}
            for t in fl0:
                n += 1; v = bn[t]; pf += v["fail"] + v["error"]; pr += v["pass"] + v["fail"] + v["error"]
                w = mn.get(t)
                if w:
                    mf += w["fail"] + w["error"]; mr += w["pass"] + w["fail"] + w["error"]; always += w["pass"] == 0
        out[mode] = {"plain flaky tests": n, "plain failures": pf, "plain runs": pr, "failures": mf, "runs": mr,
                     "fail every run": always}
    return out


def quality_rows(dirs):
    """(project, suite) -> (killed, mutants) the way scripts/quality_summary.py pools them: a suite with no kept
    test kills nothing out of the project's whole mutant set."""
    out = {}
    for d in dirs:
        for f in glob.glob(f"{ROOT}/results/{d}/*.json"):
            j = json.load(open(f))
            if not isinstance(j, dict) or "suites" not in j:
                continue
            nm = len(j["mutants"])
            for sid, s in j["suites"].items():
                out[(j["project"], sid)] = (s["killed"], s["mutants"] if s["passing"] else nm)
    return out


def strict():
    """Pooled mutation score of held out samples 1 and 2 (and the order dependent arm), normal and strict. The strict
    run (results/quality_strict/) re-measured only suites with a kept test that ever failed; every other suite scores
    the same in both."""
    base = quality_rows(["quality_guard3cl", "quality_guard3gpt", "quality_fixtures", "quality_od",
                         "quality_fixtures_od", "quality_od_random"])
    st = quality_rows(["quality_strict"])
    out = {}
    for model in ("sonnet", "haiku", "gpt54mini", "gpt41mini"):
        for prompt in ("heldout", "heldoutseed", "heldoutiso", "plain", "plainseed", "plainiso"):
            ks = [k for k in base if k[1].split("_")[0] == model and k[1].split("_")[1] == prompt
                  and (prompt.startswith("plain") or k[1].split("_")[2] in ("1", "2"))]
            if not ks:
                continue
            kn = sum(base[k][0] for k in ks); mn = sum(base[k][1] for k in ks)
            kst = sum(st.get(k, base[k])[0] for k in ks); mst = sum(st.get(k, base[k])[1] for k in ks)
            out[f"{model} {prompt}"] = {"suites": len(ks), "re-measured": sum(k in st for k in ks),
                                        "mutation": round(100 * kn / mn, 1), "strict": round(100 * kst / mst, 1)}
    return out


def mutation_change(B=10000):
    """Change in pooled mutation score of held out samples 1 and 2 under M1 and M2, per model: the change, a 95%
    bootstrap interval over projects, and the projects whose pooled score falls, rises, or stays (with a two sided
    sign test)."""
    import random
    from scipy.stats import binomtest
    base = quality_rows(["quality_guard3cl", "quality_guard3gpt", "quality_fixtures"])
    out = {}
    for model in ("sonnet", "haiku", "gpt54mini", "gpt41mini"):
        for fix in ("heldoutseed", "heldoutiso"):
            per = {}
            for (proj, sid), (k, m) in base.items():
                mo, pr, i = sid.split("_")
                if mo != model or i not in ("1", "2") or pr not in ("heldout", fix):
                    continue
                if (proj, f"{model}_heldout_{i}") not in base or (proj, f"{model}_{fix}_{i}") not in base:
                    continue
                d = per.setdefault(proj, [0, 0, 0, 0]); j = 0 if pr == "heldout" else 2
                d[j] += k; d[j + 1] += m
            ps = sorted(per)
            if not ps:
                continue
            def diff(sample):
                a = sum(per[x][0] for x in sample); am = sum(per[x][1] for x in sample)
                b = sum(per[x][2] for x in sample); bm = sum(per[x][3] for x in sample)
                return 100 * b / bm - 100 * a / am if am and bm else 0.0
            rnd = random.Random(1); boots = sorted(diff([rnd.choice(ps) for _ in ps]) for _ in range(B))
            down = sum(per[x][2] / per[x][3] < per[x][0] / per[x][1] for x in ps if per[x][1] and per[x][3])
            up = sum(per[x][2] / per[x][3] > per[x][0] / per[x][1] for x in ps if per[x][1] and per[x][3])
            out[f"{model} {fix}"] = {"projects": len(ps), "change": round(diff(ps), 1),
                                     "ci": [round(boots[int(0.025 * B)], 1), round(boots[int(0.975 * B) - 1], 1)],
                                     "projects down": down, "projects up": up,
                                     "sign p": round(binomtest(down, down + up).pvalue, 3) if down + up else 1.0}
    return out


def cleaner_coverage():
    """Confirmed held-out victims (results/cleaners/) and how many have a cleaner the patch could run."""
    n = c = 0
    for f in glob.glob(f"{ROOT}/results/cleaners/*.json"):
        for t in json.load(open(f))["victims"]:
            if "heldout" in t.get("suite", "") and t.get("confirmed"):
                n += 1; c += bool(t["cleaners"])
    return {"confirmed held-out victims": n, "with a cleaner": c}


def arm_order_dependence(cats):
    """Order dependent kept flaky tests on the arm against the 41 projects: per test, per file (files that run: 422 and
    1,281, Table 2), and per project at equal effort (samples 1 to 4 on both), with Fisher's exact tests."""
    from scipy.stats import fisher_exact
    files, projs, projs4, tests = collections.defaultdict(set), collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
    for (p, s, t), (arm, m, c) in cats.items():
        if c != "test order dependency":
            continue
        arm = "held out" if arm == "held out" else "arm"
        tests[arm] += 1; files[arm].add((p, s)); projs[arm].add(p)
        if int(s.split("_")[-1]) <= 4: projs4[arm].add(p)
    def fx(a, na, b, nb): return round(float(fisher_exact([[a, na - a], [b, nb - b]]).pvalue), 3)
    return {"tests": dict(tests), "files": {k: len(v) for k, v in files.items()}, "projects": {k: len(v) for k, v in projs.items()},
            "projects samples 1-4": {k: len(v) for k, v in projs4.items()},
            "fisher p tests": fx(tests["arm"], 7852, tests["held out"], 22015),
            "fisher p files": fx(len(files["arm"]), 422, len(files["held out"]), 1281),
            "fisher p projects samples 1-4": fx(len(projs4["arm"]), 27, len(projs4["held out"]), 41)}


def od_arm():
    """Order dependent arm, all 27 projects (first 17: results/matched_od; random 10: results/matched_od_random), plain,
    M1, and M2, counted with the rules of report3_numbers.py."""
    import report3_numbers as r3
    rows = r3.load(["matched_od", "matched_od_random"], "od")
    out = {}
    for m in r3.MODELS:
        for cond in ("od", "odseed", "odiso"):
            g = r3.group(rows, m, cond)
            out[f"{m} {cond}"] = {k: g[k] for k in ("suites", "imported", "kept", "flaky", "suites_with_flaky", "pct", "ci",
                                                     "projects", "shuffle_only")}
    allr = [x for x in rows if x["cond"] == "od" and x["imported"]]
    wf = [x for x in allr if x["flaky"]]
    out["all od"] = {"imported": len(allr), "kept": sum(x["kept"] for x in allr), "flaky": sum(len(x["flaky"]) for x in allr),
                     "suites_with_flaky": len(wf), "pct": round(100 * len(wf) / len(allr), 1), "ci": r3.wilson(len(wf), len(allr)),
                     "projects": sorted({x["project"] for x in wf}), "shuffle_only": sum(x["shuffle_only"] for x in allr)}
    return out


def devsuite():
    """Generated plain suites inside the developer test file (60 shuffled runs) and the whole developer test directory
    (30 runs), with the same seeds alone as the control. A developer victim fails only with the generated file present,
    in every run where the generated module runs first and in none where it does not (file runs); in the whole directory
    a developer test counts if it never fails in the baseline. A generated test counts if it flips combined and never
    alone with the same seeds."""
    out = {}
    for tag, (comb, alone, whole) in (("first 17", ("od_devsuite", "od_devsuite_alone", "od_devsuite_whole")),
                                      ("random 10", ("od_devsuite_random", "od_devsuite_random_alone", "od_devsuite_random_whole"))):
        r = collections.Counter(); vict, wvict, gen, wfiles = set(), set(), [], set()
        base480 = {}
        for bf in glob.glob(f"{ROOT}/results/od_devsuite_base480/*.json"):
            bj = json.load(open(bf)); base480[bj["project"]] = bj["configs"]["baseline"]
        for f in sorted(glob.glob(f"{ROOT}/results/{comb}/*.json")):
            j = json.load(open(f)); p = j["project"]; C = j["configs"]; b = C.get("baseline")
            if not b or not b.get("runs_done"):
                continue
            r["projects"] += 1
            af = f"{ROOT}/results/{alone}/{os.path.basename(f)}"
            A = json.load(open(af))["configs"] if os.path.exists(af) else {}
            for sid, c in C.items():
                if sid == "baseline" or not c.get("runs_done"):
                    continue
                r["combinations"] += 1; r["runs"] += c["runs_done"]
                for t, w in c["dev_failing"].items():
                    if t in b["dev_failing"] or t.startswith(("::", "pytest::")):
                        continue
                    if w.get("gen_first", 0) == c["gen_first_runs"] and not w.get("dev_first"):
                        vict.add((p, t))
                al = {x.split("::")[-1] for x in (A.get(sid) or {}).get("gen_flaky", [])}
                if sid in A:
                    gen += [(p, sid, t) for t in c["gen_flaky"] if t.split("::")[-1] not in al]
                    # denominator: generated tests that pass every alone run, and how the combined-only flips ran alone
                    an = {x.split("::")[-1]: v for x, v in A[sid]["tests"].items()}
                    r["generated tests passing every alone run"] += sum(set(v) == {"pass"} for v in an.values())
                    for t in c["gen_flaky"]:
                        n = t.split("::")[-1]
                        if n not in al:
                            v = an.get(n) or {}
                            r["combined-only flips: pass every alone run" if set(v) == {"pass"}
                              else "combined-only flips: fail every alone run" if set(v) == {"fail"}
                              else "combined-only flips: other alone"] += 1
            wf = f"{ROOT}/results/{whole}/{os.path.basename(f)}"
            W = json.load(open(wf))["configs"] if os.path.exists(wf) else {}
            wb = W.get("baseline")
            for sid, c in W.items():
                if sid == "baseline" or not wb or not c.get("runs_done"):
                    continue
                r["whole combinations"] += 1
                for t in c["dev_failing"]:
                    if t not in wb["dev_failing"] and not t.startswith(("::", "pytest::")):
                        wvict.add((p, t)); wfiles.add((p, sid))
        checked = [(p, t) for p, t in wvict if p in base480]
        out[tag] = {**r, "developer victims": sorted(vict), "whole directory victims": len(wvict),
                    "whole directory victims checked in 480 baseline runs": len(checked),
                    "of those, failing in the 480 baseline runs": sum(t in base480[p]["dev_failing"] for p, t in checked),
                    "whole directory projects": sorted({p for p, _ in wvict}),
                    "whole directory files causing a victim": sorted(wfiles),
                    "generated tests flipping only combined": len(gen),
                    "generated by project": dict(collections.Counter(p for p, _, _ in gen)),
                    "generated by model": dict(collections.Counter(s.split("_")[0] for _, s, _ in gen))}
    return out


def fixture_by_cause(cats):
    """Held-out kept flaky tests by root cause: how many stop flipping under M1 (seed) and M2 (iso)."""
    res = load_dir("matched_heldout")
    out = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for (p, sid, t), (arm, model, cat) in cats.items():
        if arm != "held out":
            continue
        m, cond, k = sid.split("_")
        for fx, label in (("seed", "M1"), ("iso", "M2")):
            o = res.get(p, {}).get(f"{m}_{cond}{fx}_{k}")
            if o is None:
                out[cat][label]["no fixture run"] += 1
                continue
            by = {name(x): v for x, v in o["tests"].items()}
            v = by.get(t)
            kind = v["kind"] if v else "missing"
            out[cat][label]["still flaky" if kind == "flaky" else "stops (" + kind + ")"] += 1
    return {c: {f: dict(v) for f, v in d.items()} for c, d in out.items()}


def main():
    cats = categories()
    out = {"categories": dict(collections.Counter(c for _, _, c in cats.values())),
           "diagnosis": diagnosis(cats), "od arm": od_arm(), "devsuite": devsuite(), "fixtures": fixtures(), "clock": clock(), "strict": strict(), "mutation change": mutation_change(), "arm order dependence": arm_order_dependence(cats), "cleaner coverage": cleaner_coverage(), "fixture by cause": fixture_by_cause(cats)}
    json.dump(out, open(f"{ROOT}/results/final_numbers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
