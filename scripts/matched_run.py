#!/usr/bin/env python3
"""Run LLM generated suites that target the same code as a known flaky human test (matched study).

For one Gruber et al. project: check out the commit, install it the same way as gruber_reproduce.py,
then for every generated suite in matched/<project>/<suite_id>/ copy its files into the project
(zz_<suite_id>/) and run the whole suite many times in fresh processes, half in file order and half in
random order (pytest-randomly) with a new hash seed. The known flaky human test is rerun too, as a
same machine control.

  python scripts/matched_run.py <Project_Name> --runs 150 --out results/matched/<Project_Name>.json

Output JSON fields
  project, sha, category (Gruber label of the human flaky test), install_ok,
  human: {runs, passed, failed, errors, reproduced, messages}
  suites: {suite_id: {model, prompt, sample, n_tests, first_run_failed (ids failing in run 1, what a one run
           filter would reject), tests: {test_id: {pass, fail, error, skip, kind, fails_file_order,
           fails_shuffled}}, flaky (ids),
           always_fail (ids), runs}}
  kind is flaky (passed and failed), always-fail, stable, or always-skip.
"""
import argparse, collections, glob, json, os, random, shutil, signal, subprocess, sys, tempfile, time
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gruber_reproduce as gr
import rerun  # NOISE_CONFIGS and stressng_cmd, shared with the library study

ROOT = gr.ROOT


def run_suite(py, repo, target_dir, timeout_s, seed, randomize, mode="main"):
    fd, xml = tempfile.mkstemp(suffix=".xml"); os.close(fd)
    # src layout projects that are not installable (fuzzylogic) put src/ on sys.path in their own tests
    path = os.pathsep.join([repo] + ([f"{repo}/src"] if os.path.isdir(f"{repo}/src") else []))
    # fixedhash mode: every run uses hash seed 0 (pytest-randomly still gets seed 7000+i), to check salted hash causes
    env = dict(os.environ, PYTHONPATH=path, PYTHONHASHSEED="0" if mode == "fixedhash" else str(seed))
    # -o python_files: a project ini can narrow collection (fossor sets python_files = test/*.py), which would skip test_gen.py
    cmd = [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--continue-on-collection-errors", f"--timeout={timeout_s}",
           "-o", "python_files=test_*.py", "--junitxml", xml]
    cmd += ["-p", "randomly", f"--randomly-seed={seed}"] if randomize else ["-p", "no:randomly"]
    if randomize and mode == "noreseed":
        cmd += ["--randomly-dont-reset-seed"]  # shuffle the order only; random, NumPy, Faker are not reseeded per test
    if mode == "forked":
        cmd += ["--forked"]  # pytest-forked: every test in its own forked process, so no in-process state is shared
    rc, out = gr.sh(cmd + [target_dir], cwd=repo, timeout=900, env=env)
    res, msgs = {}, {}
    try:
        for tc in ET.parse(xml).getroot().iter("testcase"):
            tid = f'{tc.get("classname")}::{tc.get("name")}'; st = "pass"
            for ch in tc:
                if ch.tag in ("failure", "error", "skipped"):
                    st = {"failure": "fail", "error": "error", "skipped": "skip"}[ch.tag]
                    if st != "skip": msgs[tid] = (ch.get("message") or "")[:300]
            res[tid] = st
    except Exception:
        pass
    finally:
        os.unlink(xml)
    run_suite.last_messages = msgs
    return res, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("project")
    ap.add_argument("--work", default="/tmp/matched_work"); ap.add_argument("--runs", type=int, default=150)
    ap.add_argument("--timeout", type=int, default=60); ap.add_argument("--out", required=True)
    ap.add_argument("--suites", default="*", help="comma separated globs over suite ids, e.g. '*_guard_*'")
    ap.add_argument("--stress", action="store_true", help="run every suite run under stress-ng, config i mod 10 of "
                    "rerun.py's NOISE_CONFIGS (the library study's 10 configurations), started before and stopped after the run")
    ap.add_argument("--mode", default="main", choices=["main", "noreseed", "forked", "fixedhash"],
                    help="main: the protocol of the study. noreseed: odd (shuffled) runs pass --randomly-dont-reset-seed, so "
                    "they change the order and nothing else. forked: every run also passes --forked (pytest-forked), one "
                    "process per test. fixedhash: every run uses PYTHONHASHSEED=0. All three skip the developer test control.")
    ap.add_argument("--start", type=int, default=0, help="first run index; a suite too slow for one CI job runs as "
                    "several jobs over disjoint run ranges with the same seeds, joined by scripts/join_runs.py")
    a = ap.parse_args()
    r = gr.row_for(a.project); t0 = time.time()
    d = f"{a.work}/{a.project}"; repo = f"{d}/repo"; venv = f"{d}/venv"
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    gr.sh(["git", "init", "-q", repo]); gr.sh(["git", "-C", repo, "remote", "add", "origin", r["Project_URL"]])
    gr.sh(["git", "-C", repo, "fetch", "-q", "--depth", "1", "origin", r["Project_Hash"]], env=env)
    gr.sh(["git", "-C", repo, "checkout", "-q", "FETCH_HEAD"])
    log = []
    ok, py = gr.install(repo, venv, log)
    gr.sh(["uv", "pip", "install", "-q", "-p", py, "pytest-randomly<3.16", "freezegun", "pytest-mock"]
          + (["pytest-forked==1.6.0"] if a.mode == "forked" else []))
    gr.fix_missing_modules(py, repo, r["Test_filename"], log)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = {"mode": a.mode, "stress": a.stress, "project": a.project, "sha": r["Project_Hash"], "category": r["flakiness category"], "install_ok": ok, "suites": {}}
    # control: the known flaky human test, same number of runs, file order
    hc = collections.Counter(); hm = []
    for i in range(a.runs if a.mode == "main" else 0):
        out_res, _ = gr.run_once(py, repo, r["Test_funcname"], r["Test_filename"], 120)
        sts = [s for _, s, _ in out_res]
        st = "fail" if "fail" in sts else "error" if "error" in sts else "pass" if "pass" in sts else "skip"
        hc[st] += 1
        for _, s, m in out_res:
            if s in ("fail", "error") and m and m not in hm and len(hm) < 3: hm.append(m)
        if i == 0 and (not out_res or all(s == "error" for s in sts)): break
    res["human"] = {"runs": sum(hc.values()), "passed": hc["pass"], "failed": hc["fail"], "errors": hc["error"],
                    "reproduced": hc["pass"] > 0 and hc["fail"] + hc["error"] > 0, "messages": hm}
    pats = a.suites.split(",")
    if a.suites.startswith("@"):  # @file.json: {project: [suite ids]}, the suites to run in each project
        pats = json.load(open(f"{ROOT}/{a.suites[1:]}")).get(a.project, [])
    sdirs = sorted({d for pat in pats for d in glob.glob(f"{ROOT}/matched/{a.project}/{pat}/")})
    for sdir in sdirs:
        sid = os.path.basename(sdir.rstrip("/"))
        model, prompt, sample = (sid.split("_") + ["", "", ""])[:3]
        dst = f"{repo}/zz_{sid}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
        for f in glob.glob(f"{sdir}/*.py") + glob.glob(f"{sdir}/cleaners.json") + glob.glob(f"{sdir}/clock_mode.txt"):
            # a conftest.py is copied only for the M1 and M2 mitigation suites (mitigations/seed_conftest.py, isolate_conftest.py)
            if os.path.basename(f) == "__init__.py" or (os.path.basename(f) == "conftest.py" and not prompt.endswith(("seed", "iso", "isoplus", "clean", "frozen", "tick"))): continue
            shutil.copy(f, dst)
        hist = collections.defaultdict(collections.Counter); first_fail = []
        # per run outcome of every test, one letter per run in run order (P pass, F fail, E error, S skip, - missing),
        # so the k run filters can be measured on consecutive real runs; and the first failure message of each test
        seq = collections.defaultdict(lambda: ["-"] * a.runs); first_msg = {}
        fails_by_order = collections.defaultdict(collections.Counter); nonterminating = False
        for i in range(a.start, a.runs):
            seed = 7000 + i
            noise = None
            if a.stress:
                noise = subprocess.Popen(rerun.stressng_cmd(rerun.NOISE_CONFIGS[i % len(rerun.NOISE_CONFIGS)]),
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                time.sleep(1)
            try:
                out_res, tail = run_suite(py, repo, f"zz_{sid}", a.timeout, seed, randomize=(i % 2 == 1), mode=a.mode)
            finally:
                if noise:
                    os.killpg(noise.pid, signal.SIGKILL); noise.wait()
            if i == a.start:
                first_fail = sorted(t for t, s in out_res.items() if s in ("fail", "error"))
                if tail.startswith("TIMEOUT"):
                    # the filter run did not exit in 15 minutes (a test that never ends, or threads that keep the
                    # process alive): recorded as non terminating and not rerun
                    nonterminating = True
            for t, m in getattr(run_suite, "last_messages", {}).items():
                first_msg.setdefault(t, m)
            for t, s in out_res.items():
                hist[t][s] += 1
                seq[t][i] = s[0].upper()
                if s in ("fail", "error"): fails_by_order[t]["shuffled" if i % 2 else "file"] += 1
            if nonterminating: break
        tests = {}
        for t, c in hist.items():
            p, f = c["pass"], c["fail"] + c["error"]
            kind = "flaky" if p and f else "always-fail" if f else "always-skip" if not p else "stable"
            tests[t] = {"pass": p, "fail": c["fail"], "error": c["error"], "skip": c["skip"], "kind": kind,
                        "fails_file_order": fails_by_order[t]["file"], "fails_shuffled": fails_by_order[t]["shuffled"],
                        "sequence": "".join(seq[t]), "first_message": first_msg.get(t)}
        res["suites"][sid] = {"model": model, "prompt": prompt, "sample": sample, "runs": a.runs - a.start, "start": a.start, "n_tests": len(tests),
                              "first_run_failed": first_fail, "tests": tests,
                              "flaky": sorted(t for t, v in tests.items() if v["kind"] == "flaky"),
                              "always_fail": sorted(t for t, v in tests.items() if v["kind"] == "always-fail")}
        if nonterminating: res["suites"][sid]["nonterminating"] = True
        json.dump(res, open(a.out, "w"), indent=1)  # after every suite, so a job that hits its time limit keeps the rest
        print(f"[{a.project}/{sid}] tests={len(tests)} flaky={len(res['suites'][sid]['flaky'])} "
              f"always_fail={len(res['suites'][sid]['always_fail'])}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
