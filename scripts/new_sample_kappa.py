#!/usr/bin/env python3
"""Out-of-sample check of the root cause rule: Cohen's kappa between the blind labels of 40 held-out kept flaky tests
(results/root_causes/new_sample_labels.csv, AI-assisted, see its notes) and the rule, as applied in the report
(rule_categories.rule with the six code-read projects and the fixed hash seed check, via final_numbers.categories).

The csv's rule_category column is the rule as it stood when the labels were made (before the fixed hash seed check);
both are reported, on all 40 and on the 30 the rule itself assigns (10 are in hand-read projects). Writes results/root_causes/new_sample_kappa.json.
  python scripts/new_sample_kappa.py
"""
import csv, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kappa import norm, kappa  # noqa: E402
import final_numbers as fn  # noqa: E402

OD = "test order dependency"


def main():
    rows = list(csv.DictReader(open(f"{ROOT}/results/root_causes/new_sample_labels.csv")))
    cats = fn.categories()
    import rule_categories as rc
    now, before, now_rule, before_rule = [], [], [], []
    for r in rows:
        lab = norm(r["manas_category"])
        rule_now = norm(cats[(r["project"], r["suite"], r["test"])][2])
        now.append((lab, rule_now)); before.append((lab, norm(r["rule_category"])))
        if r["project"] not in rc.OVERRIDE:  # assigned by the rule, not by a hand-read project mechanism
            now_rule.append((lab, rule_now)); before_rule.append((lab, norm(r["rule_category"])))
    out = {"labeler": "Manas Pathak (blind: model and mechanism hidden; AI-assisted, see the notes column)", "n": len(rows)}
    out["rule assigned (not in a hand-read project)"] = len(now_rule)
    for name, pairs in (("vs_rule", now), ("vs_rule_before_fixed_hash_check", before),
                        ("rule_assigned_only", now_rule), ("rule_assigned_only_before_fixed_hash_check", before_rule)):
        k, a = kappa(pairs)
        ko, ao = kappa([(x == OD, y == OD) for x, y in pairs])
        out[name] = {"category": {"kappa": k, "agreement": a}, "order_dependent": {"kappa": ko, "agreement": ao},
                     "disagreements": sorted(f"{x} -> {y}" for x, y in pairs if x != y)}
    json.dump(out, open(f"{ROOT}/results/root_causes/new_sample_kappa.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
