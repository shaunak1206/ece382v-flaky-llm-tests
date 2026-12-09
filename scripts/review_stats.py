#!/usr/bin/env python3
"""Statistics added to the final report after review: intervals that respect clustering by project, project level tests
of the fixtures, file order only prevalence, and root causes counted by file.

  cluster      95% interval of the share of files with a kept flaky test from a bootstrap over projects (10,000 draws,
               seed 0), per model for the held out files and the order dependent arm, and for the Sonnet 5.5 minus
               GPT 4.1 mini gap
  fixtures     per model, projects with fewer files with a kept flaky test under M1 (M2) than plain against projects
               with more, and the exact two sided sign test over them; the same pooled over models (a project per model)
  file_order   files with a kept test that fails in at least one file order run (even runs), per model: the prevalence
               a CI that never reorders tests would see
  causes       files and projects behind each root cause and model (rule_categories.py categories)
  library      the library study at the file level (results/scale_summary.json)
  devbase      developer suite baseline of the known flaky code study (results/dev_baseline_known_flaky/, od_devsuite.py
               --whole --suites none --runs 200 --alternate): developer tests and test files that pass and fail in the
               200 runs, with and without the flaky developer test that selected the project

Writes results/review_stats.json and prints it.
  python scripts/review_stats.py
"""
import collections, glob, json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import final_numbers as fn  # noqa: E402
import report3_numbers as r3  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

MODELS = ["sonnet", "haiku", "gpt54mini", "gpt41mini"]


def boot(rows, n=10000, seed=0):
    """rows: project -> (files with a kept flaky test, imported files). Percentile interval of the pooled share."""
    ps = sorted(rows); rng = random.Random(seed); xs = []
    for _ in range(n):
        s = [rows[rng.choice(ps)] for _ in ps]
        k, m = sum(a for a, _ in s), sum(b for _, b in s)
        xs.append(100 * k / m if m else 0)
    xs.sort()
    return [round(xs[int(0.025 * n)], 1), round(xs[int(0.975 * n) - 1], 1)]


def per_project(rows, model, cond):
    out = collections.defaultdict(lambda: [0, 0])
    for x in rows:
        if x["model"] == model and x["cond"] == cond and x["imported"]:
            out[x["project"]][0] += bool(x["flaky"]); out[x["project"]][1] += 1
    return {p: tuple(v) for p, v in out.items()}


def cluster():
    held = r3.load(["matched_heldout"], "heldout")
    od = r3.load(["matched_od", "matched_od_random"], "od")
    out = {}
    for arm, rows, cond in (("held out", held, "heldout"), ("od", od, "od")):
        for m in MODELS:
            pp = per_project(rows, m, cond)
            k, n = sum(a for a, _ in pp.values()), sum(b for _, b in pp.values())
            out[f"{arm} {m}"] = {"files": n, "with flaky": k, "pct": round(100 * k / n, 1), "ci": boot(pp)}
        pp = collections.defaultdict(lambda: [0, 0])
        for m in MODELS:
            for p, (a, b) in per_project(rows, m, cond).items():
                pp[p][0] += a; pp[p][1] += b
        pp = {p: tuple(v) for p, v in pp.items()}
        k, n = sum(a for a, _ in pp.values()), sum(b for _, b in pp.values())
        out[f"{arm} all"] = {"files": n, "with flaky": k, "pct": round(100 * k / n, 1), "ci": boot(pp)}
    # gap Sonnet minus GPT 4.1 mini, resampling the 41 projects jointly
    a, b = per_project(held, "sonnet", "heldout"), per_project(held, "gpt41mini", "heldout")
    ps = sorted(set(a) | set(b)); rng = random.Random(1); xs = []
    for _ in range(10000):
        s = [rng.choice(ps) for _ in ps]
        ka, na = sum(a.get(p, (0, 0))[0] for p in s), sum(a.get(p, (0, 0))[1] for p in s)
        kb, nb = sum(b.get(p, (0, 0))[0] for p in s), sum(b.get(p, (0, 0))[1] for p in s)
        xs.append(100 * (kb / nb - ka / na))
    xs.sort()
    out["gap gpt41mini minus sonnet"] = [round(xs[250], 1), round(xs[9749], 1)]
    return out


def fixtures():
    held = r3.load(["matched_heldout"], "heldout")
    out, pooled = {}, collections.Counter()
    for fx in ("heldoutseed", "heldoutiso"):
        for m in MODELS:
            a, b = per_project(held, m, "heldout"), per_project(held, m, fx)
            better = sum(1 for p in a if a[p][0] > b.get(p, (0, 0))[0])
            worse = sum(1 for p in a if a[p][0] < b.get(p, (0, 0))[0])
            out[f"{m} {fx}"] = {"projects better": better, "projects worse": worse,
                                "sign p": round(binomtest(better, better + worse).pvalue, 4) if better + worse else None}
            pooled[(fx, "better")] += better; pooled[(fx, "worse")] += worse
        bt, wr = pooled[(fx, "better")], pooled[(fx, "worse")]
        out[f"all {fx}"] = {"project-models better": bt, "worse": wr, "sign p": binomtest(bt, bt + wr).pvalue}
        # project level: flaky files summed over the four models, so each project counts once
        dev = set(open(f"{ROOT}/results/gruber/matched_projects.txt").read().split()[:17]) | {"jmcm", "pypfm", "torch-gpt-2"}
        a, b = collections.Counter(), collections.Counter()
        for m in MODELS:
            for p, (k, _) in per_project(held, m, "heldout").items(): a[p] += k
            for p, (k, _) in per_project(held, m, fx).items(): b[p] += k
        # unseen projects whose earlier (E2 plain or guard) files already had a labeled kept flaky test
        # (results/root_causes/labels.json) before M1 and M2 were frozen
        seen = {r["project"] for r in json.load(open(f"{ROOT}/results/root_causes/labels.json"))
                if (r.get("suite") or "").split("_")[0] in MODELS} - dev
        for name, keep in (("all projects", lambda p: True), ("unseen projects", lambda p: p not in dev),
                           ("unseen projects without earlier flaky tests", lambda p: p not in dev and p not in seen)):
            ps = [p for p in a if keep(p)]
            bt, wr = sum(a[p] > b[p] for p in ps), sum(a[p] < b[p] for p in ps)
            out[f"{name} {fx}"] = {"projects": len(ps), "projects better": bt, "worse": wr,
                                   "flaky files": [sum(a[p] for p in ps), sum(b[p] for p in ps)],
                                   "sign p": binomtest(bt, bt + wr).pvalue}
        out["unseen projects with earlier flaky tests"] = sorted(seen)
    return out


def file_order():
    r3.load(["matched_heldout"], "heldout")
    res = fn.load_dir("matched_heldout")
    out = {}
    for m in MODELS:
        n = k = 0
        for p, ss in res.items():
            for sid, s in ss.items():
                if not sid.startswith(f"{m}_heldout_") or all(t.startswith("::") for t in s["tests"]):
                    continue
                n += 1
                first = set(s["first_run_failed"])
                k += any(v["kind"] == "flaky" and v.get("fails_file_order", 0) > 0 for t, v in s["tests"].items() if t not in first)
        out[m] = {"files": n, "with a test failing in file order": k, "pct": round(100 * k / n, 1)}
    return out


def causes():
    cats = fn.categories()
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: {"tests": 0, "files": set(), "projects": set()}))
    for (p, sid, t), (arm, model, cat) in cats.items():
        if arm != "held out":
            continue
        c = out[cat][model]; c["tests"] += 1; c["files"].add((p, sid)); c["projects"].add(p)
    return {cat: {m: {"tests": v["tests"], "files": len(v["files"]), "projects": len(v["projects"])} for m, v in d.items()}
            for cat, d in out.items()}


def library(skip=("human",)):
    """skip=("human", "llm_tests") leaves out the agent condition (outside the scenario)."""
    j = json.load(open(f"{ROOT}/results/scale_summary.json"))
    gen = [x for x in j["flaky"] if x["cond"] not in skip]
    files = {(x["cond"], x["proj"]) for x in gen}
    pp = collections.defaultdict(lambda: [0, 0])  # 7 conditions x 12 libraries, one file each
    libs = sorted({s.split("/")[1] for s in json.load(open(f"{ROOT}/results/characterize.json"))["suites"] if s.startswith("human/")})
    conds = [c for c in j["pooled"] if c not in skip]
    for lib in libs:
        for c in conds:
            pp[lib][0] += (c, lib) in files; pp[lib][1] += 1
    pp = {p: tuple(v) for p, v in pp.items()}
    tests = sum(v["tests"] for c, v in j["pooled"].items() if c not in skip)
    return {"files": len(conds) * len(libs), "files with flaky": len(files), "projects": len({p for _, p in files}),
            "ci": boot(pp), "kept tests": tests, "flaky tests": len(gen),
            "developer libraries with flaky": len({x["proj"] for x in j["flaky"] if x["cond"] == "human"}),
            # chance each flaky generated test is caught in 200 runs, as the developer tests ran
            "expected flaky at 200 runs": sum(1 - (1 - x["rate"]) ** 200 for x in gen)}


def devbase(d=f"{ROOT}/results/dev_baseline_known_flaky"):
    if not os.path.isdir(d):
        return None
    tot = collections.Counter(); per = {}; pp = {}; devn = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue
        j = json.load(open(f"{d}/{f}")); c = j.get("configs", {}).get("baseline")
        if not c or not c.get("tests"):
            tot["projects without a result"] += 1; continue
        sel = j["od_test"]
        ran = {t: v for t, v in c["tests"].items() if v.get("pass")}
        flaky = {t for t, v in ran.items() if v.get("fail", 0) + v.get("error", 0)}
        other = {t for t in flaky if t.split("::")[-1].split("[")[0] != sel}
        def fileof(t):  # junit classname: dotted module path, then any test class names
            parts = t.split("::")[0].split(".")
            while len(parts) > 1 and parts[-1][:1].isupper():
                parts.pop()
            return ".".join(parts)
        nm = lambda t: t.split("::")[-1].split("[")[0]
        selfiles = {fileof(t) for t in ran if nm(t) == sel}
        files = {fileof(t) for t in ran if nm(t) != sel}  # files that hold at least one other test
        tot["tests other"] += sum(nm(t) != sel for t in ran)
        for t in ran:
            if nm(t) != sel:
                key = "selecting file" if fileof(t) in selfiles else "other files"
                tot[f"tests in {key}"] += 1; tot[f"flaky in {key}"] += t in other
        devn[j["project"]] = (len(other), sum(nm(t) != sel for t in ran))
        if files:
            pp[j["project"]] = (len({fileof(t) for t in other}), len(files))
        per[j["project"]] = {"runs": c["runs_done"], "tests": len(ran), "flaky": len(flaky), "flaky other": len(other),
                             "files": len(files), "files flaky other": len({fileof(t) for t in other})}
        tot["projects"] += 1; tot["tests"] += len(ran); tot["flaky"] += len(flaky); tot["flaky other"] += len(other)
        tot["files"] += len(files); tot["files flaky other"] += len({fileof(t) for t in other})
        tot["selecting files with other tests"] += len(set(files) & selfiles)
        tot["files flaky other, selecting file"] += len({fileof(t) for t in other} & selfiles)
        tot["projects flaky other"] += bool(other); tot["selecting test flips"] += any(
            t.split("::")[-1].split("[")[0] == sel for t in flaky)
    tot["files ci"] = boot({p: v for p, v in pp.items() if v[1]})
    # generated held-out tests counted by the developer rule (passes in some run: stable or flaky, not
    # always-skip or always-fail), on the projects that have other developer tests, against those tests
    from scipy.stats import fisher_exact
    gen = collections.defaultdict(lambda: [0, 0])
    for f in glob.glob(f"{ROOT}/results/matched_heldout/*.json"):
        j = json.load(open(f))
        for sid, s in j["suites"].items():
            if "_heldout_" in sid:
                for v in s.get("tests", {}).values():
                    if v.get("kind") in ("flaky", "stable"):
                        gen[j["project"]][1] += 1; gen[j["project"]][0] += v["kind"] == "flaky"
    ps = [p for p in pp]
    gf = [0, 0, set()]  # generated files with an ever-passing test, with a flipping one, and their projects
    gpp = collections.defaultdict(lambda: [0, 0])  # per project, for the bootstrap interval
    for f in glob.glob(f"{ROOT}/results/matched_heldout/*.json"):
        j = json.load(open(f))
        if j["project"] not in pp:
            continue
        for sid, s in j["suites"].items():
            ts = [v for v in s.get("tests", {}).values() if v.get("kind") in ("flaky", "stable")] if "_heldout_" in sid else []
            if ts:
                gf[0] += 1; fl_ = any(v["kind"] == "flaky" for v in ts); gf[1] += fl_
                if fl_: gf[2].add(j["project"])
                gpp[j["project"]][0] += fl_; gpp[j["project"]][1] += 1
    tot["generated files same rule same projects (files, with a flip, projects)"] = [gf[0], gf[1], len(gf[2])]
    tot["generated files same rule same projects ci"] = boot({p: tuple(v) for p, v in gpp.items()})
    g = [sum(gen[p][0] for p in ps), sum(gen[p][1] for p in ps)]
    tot["projects with other tests"] = len(ps)
    tot["generated same rule same projects"] = g
    # per-project sign test: is the generated flip rate above or below the developer one (other tests)?
    from scipy.stats import binomtest
    hi = lo = 0
    for pr in ps:
        dn = devn[pr]; gr = gen[pr][0] / gen[pr][1] if gen[pr][1] else None
        if gr is None or not dn[1]:
            continue
        dr = dn[0] / dn[1]
        hi += gr > dr; lo += gr < dr
    tot["projects generated rate higher/lower"] = [hi, lo]
    tot["sign p projects"] = binomtest(hi, hi + lo).pvalue if hi + lo else None
    tot["fisher p same rule"] = fisher_exact([[g[0], g[1] - g[0]], [tot["flaky other"], tot["tests other"] - tot["flaky other"]]])[1]
    return {"total": dict(tot), "projects": per}


def kept_skipped():
    """Kept held-out tests (run 0 does not fail) and how many of them are skipped in every run."""
    kept = skipped = 0
    for f in glob.glob(f"{ROOT}/results/matched_heldout/*.json"):
        for s in json.load(open(f))["suites"].values():
            if s.get("prompt") != "heldout":
                continue
            for v in s["tests"].values():
                q = v.get("sequence", "")
                if q:
                    kept += q[0] not in "FE"; skipped += set(q) == {"S"}
    return {"kept": kept, "skipped in every run": skipped}


def library_causes():
    """The in-scenario library study's kept flaky tests by condition and library, with the perturbation modes in which
    they failed (results/scale_summary.json; mechanisms in results/root_causes/labels.json and results/why_analysis.md)."""
    j = json.load(open(f"{ROOT}/results/scale_summary.json"))
    c = collections.Counter((x["cond"], x["proj"], x["modes"] if isinstance(x["modes"], str) else ",".join(x["modes"]))
                            for x in j["flaky"] if x["cond"] not in ("human", "llm_tests"))
    return [{"condition": a, "library": b, "modes": m, "tests": n} for (a, b, m), n in sorted(c.items())]


def library_developer_ever_passing():
    """Library developer tests (results/runs_scale/human, 200 runs over three modes) that pass in some run, and those
    of them that also fail: the same ever-passing denominator as the known flaky projects' developer baseline."""
    import glob, os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import analyze_scale as a
    ever = flip = 0
    for f in sorted(glob.glob(f"{a.R}/runs_scale/human/*.both.json")):
        proj = os.path.basename(f).split(".")[0]; agg = collections.defaultdict(collections.Counter)
        for m in ("both", "tz", "stressng"):
            p = f"{a.R}/runs_scale/human/{proj}.{m}.json"
            if not os.path.exists(p): continue
            for tid, v in json.load(open(p))["tests"].items():
                if a.pseudo(tid): continue
                c = v["counts"]; agg[tid]["pass"] += c.get("pass", 0); agg[tid]["fail"] += c.get("fail", 0) + c.get("error", 0)
        for c in agg.values():
            if c["pass"]: ever += 1; flip += bool(c["fail"])
    # generated library tests outside the agent condition under the same rule (pass in some run, all collected)
    gever = gflip = 0; gfiles = 0; gflipfiles = 0; gprojs = set()
    for cond in a.LABEL:
        if cond in ("human", "llm_tests"): continue
        for f in sorted(glob.glob(f"{a.R}/runs_scale/{cond}/*.both.json")):
            proj = os.path.basename(f).split(".")[0]; agg = collections.defaultdict(collections.Counter)
            for m in ("both", "tz", "stressng"):
                p = f"{a.R}/runs_scale/{cond}/{proj}.{m}.json"
                if not os.path.exists(p): continue
                for tid, v in json.load(open(p))["tests"].items():
                    if a.pseudo(tid): continue
                    c = v["counts"]; agg[tid]["pass"] += c.get("pass", 0); agg[tid]["fail"] += c.get("fail", 0) + c.get("error", 0)
            gfiles += 1; n0 = gflip
            for c in agg.values():
                if c["pass"]: gever += 1; gflip += bool(c["fail"])
            if gflip > n0: gflipfiles += 1; gprojs.add(proj)
    from scipy.stats import fisher_exact
    return {"ever-passing": ever, "flip": flip,
            "fisher p vs 14 of 6857 generated": round(float(fisher_exact([[14, 6857 - 14], [flip, ever - flip]]).pvalue), 3),
            "generated ever-passing": gever, "generated flip": gflip, "generated files": gfiles,
            "generated files with a flip": gflipfiles, "generated projects with a flip": len(gprojs),
            "fisher p same rule": round(float(fisher_exact([[gflip, gever - gflip], [flip, ever - flip]]).pvalue), 3)}


def odds_ratios(dev):
    """Conditional odds ratios (generated vs developer flips) with 95% intervals for the two non-significant
    comparisons in RQ1: libraries (outside the agent condition) and the known flaky projects outside the flaky
    developer test's file."""
    from scipy.stats.contingency import odds_ratio
    t = dev["total"]; g, gn = t["generated same rule same projects"]
    lib = library_developer_ever_passing()
    rows = {"libraries": (14, 6857, lib["flip"], lib["ever-passing"]),
            "libraries, same rule": (lib["generated flip"], lib["generated ever-passing"], lib["flip"], lib["ever-passing"]),
            "known flaky, other files": (g, gn, t["flaky in other files"], t["tests in other files"]),
            "known flaky, all other developer tests": (g, gn, t["flaky other"], t["tests other"])}
    out = {}
    for k, (a, n, c, m) in rows.items():
        r = odds_ratio([[a, n - a], [c, m - c]]); lo, hi = r.confidence_interval(0.95)
        out[k] = {"odds ratio": round(float(r.statistic), 2), "ci": [round(float(lo), 2), round(float(hi), 2)]}
    return out


def main():
    out = {"library developer ever-passing": library_developer_ever_passing(), "cluster": cluster(), "fixtures": fixtures(), "file_order": file_order(), "causes": causes(),
           "library": library(), "library in scenario": library(("human", "llm_tests")), "devbase": devbase(),
           "held-out kept": kept_skipped(), "library causes": library_causes()}
    out["odds ratios"] = odds_ratios(out["devbase"])
    json.dump(out, open(f"{ROOT}/results/review_stats.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
