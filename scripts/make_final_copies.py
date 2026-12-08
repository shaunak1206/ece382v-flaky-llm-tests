#!/usr/bin/env python3
"""Final report mitigation copies, each the suite's test_gen.py unchanged plus a conftest.py:
  <model>_<prompt>isoplus_<k>/  M2+ (mitigations/isoplus_conftest.py): every held out and order dependent arm suite with
                                a flaky test (results/flaky_suites_*.json), and held out samples 1 and 2 of every
                                model and project, to count the stable tests M2+ breaks
  <model>_<prompt>clean_<k>/    the cleaner patch (mitigations/cleaner_conftest.py, plus cleaners.json): every suite
                                with a confirmed victim that has a cleaner (results/cleaners/)
Also writes results/final_suites_{isoplus,clean,breakage}.json ({project: [suite ids]}) for matched_run.py --suites @file.

  python scripts/make_final_copies.py
"""
import glob, json, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def copy(project, sid, suffix, conftest, extra=None):
    model, prompt, k = sid.split("_")
    dst = f"{ROOT}/matched/{project}/{model}_{prompt}{suffix}_{k}"
    os.makedirs(dst, exist_ok=True)
    shutil.copy(f"{ROOT}/matched/{project}/{sid}/test_gen.py", f"{dst}/test_gen.py")
    shutil.copy(f"{ROOT}/mitigations/{conftest}", f"{dst}/conftest.py")
    if extra:
        json.dump(extra, open(f"{dst}/cleaners.json", "w"), indent=1)
    return os.path.basename(dst)


iso, brk, cln = {}, {}, {}
for name in ("heldout", "od"):
    for p, sids in json.load(open(f"{ROOT}/results/flaky_suites_{name}.json")).items():
        iso.setdefault(p, []).extend(copy(p, s, "isoplus", "isoplus_conftest.py") for s in sids)
for p in open(f"{ROOT}/results/gruber/matched_projects.txt").read().split():
    for m in ("sonnet", "haiku", "gpt54mini", "gpt41mini"):
        for k in (1, 2):
            sid = f"{m}_heldout_{k}"
            if os.path.exists(f"{ROOT}/matched/{p}/{sid}/test_gen.py"):
                brk.setdefault(p, []).append(copy(p, sid, "isoplus", "isoplus_conftest.py"))
for f in sorted(glob.glob(f"{ROOT}/results/cleaners/*.json")):
    j = json.load(open(f)); by = {}
    for v in j["victims"]:
        if v["confirmed"] and v["cleaners"]:
            by.setdefault(v["suite"], {})[v["test"]] = v["cleaners"][0]
    for sid, mp in by.items():
        cln.setdefault(j["project"], []).append(copy(j["project"], sid, "clean", "cleaner_conftest.py", mp))
for n, d in (("isoplus", iso), ("breakage", brk), ("clean", cln)):
    d = {p: sorted(set(v)) for p, v in d.items()}
    json.dump(d, open(f"{ROOT}/results/final_suites_{n}.json", "w"), indent=1)
    print(n, len(d), "projects", sum(map(len, d.values())), "suites")
