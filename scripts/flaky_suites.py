#!/usr/bin/env python3
"""Suites with at least one flaky test (kept or removed) in their 200 plain runs, for the diagnostic reruns of the final
report (matched_run.py --mode noreseed / forked, and the M2+ and cleaner patch copies). Writes
results/flaky_suites_<set>.json, {project: [suite ids]}.
  heldout: held out sample, plain (results/matched_heldout, *_heldout_*)      od: order dependent arm (results/matched_od, *_plain_*)

  python scripts/flaky_suites.py
"""
import glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for name, rdir, pat in (("heldout", "matched_heldout", r"_heldout_\d+$"), ("od", "matched_od", r"_plain_\d+$")):
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/results/{rdir}/*.json")):
        j = json.load(open(f))
        sids = sorted(s for s, v in j["suites"].items() if re.search(pat, s) and v.get("flaky"))
        if sids: out[j["project"]] = sids
    json.dump(out, open(f"{ROOT}/results/flaky_suites_{name}.json", "w"), indent=1)
    print(name, len(out), "projects", sum(map(len, out.values())), "suites")
