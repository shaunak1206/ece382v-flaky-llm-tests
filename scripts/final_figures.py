#!/usr/bin/env python3
"""Vector figures of the final report (final/figs/*.pdf).

  fig_prevalence.pdf  share of held out suites with a kept flaky test per model, plain and with M1 and M2, 95% Wilson
                      intervals (results/report3_numbers.json)
  fig_krun.pdf        flaky held out tests that a k run filter still keeps, k = 1..20, file order, shuffled, and
                      alternating runs, from the run order sequences of results/matched_heldout/ (plain suites)

  python scripts/final_figures.py
"""
import glob, json, math, os
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/final/figs"
import matplotlib.font_manager as _fm
for _f in glob.glob(os.path.expanduser("~/Library/Caches/TectonicProject.Tectonic/bundles/data/*/LinLibertine_R.otf"))[:1]:
    _fm.fontManager.addfont(_f)  # the body font of acmart, so the figure matches the text
plt.rcParams.update({"font.family": "serif", "font.serif": ["Linux Libertine O", "Times New Roman"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#444444", "axes.labelcolor": "#222222", "xtick.color": "#444444", "ytick.color": "#444444"})
COL = {"plain": "#555555", "M1": "#E69F00", "M2": "#0072B2", "M2+": "#009E73"}
MODELS = [("sonnet", "Sonnet 5.5"), ("haiku", "Haiku 5.5"), ("gpt54mini", "GPT 5.4 mini"), ("gpt41mini", "GPT 4.1 mini")]


def prevalence():
    N = json.load(open(f"{ROOT}/results/report3_numbers.json"))["heldout"]
    fig, ax = plt.subplots(figsize=(3.35, 1.85))
    for i, (m, label) in enumerate(MODELS):
        for j, (suffix, name) in enumerate((("", "plain"), ("seed", "M1"), ("iso", "M2"))):
            g = N[f"{m}_heldout{suffix}"]; y = i + (j - 1) * 0.24
            lo, hi = g["ci"]
            ax.plot([lo, hi], [y, y], color=COL[name], lw=1.2, solid_capstyle="round")
            ax.plot(g["pct"], y, "o", ms=4.2, color=COL[name], mec="white", mew=0.6, label=name if i == 0 else None, zorder=3)
            ax.text(hi + 0.4, y, f'{g["suites_with_flaky"]}', va="center", fontsize=6.5, color="#333333")
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([l for _, l in MODELS]); ax.invert_yaxis()
    ax.set_xlabel("Held out suites with a kept flaky test (%)"); ax.set_xlim(0, 20)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.1, ncol=3, columnspacing=0.8, bbox_to_anchor=(1.0, 1.12))
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_prevalence.pdf"); plt.close(fig)


def krun():
    """Of the held out tests that both pass and fail in their 200 runs (kept or not), how many a check of k runs
    would keep: file order (even runs), shuffled (odd runs), and our alternating run order, k = 1..10."""
    seqs = []
    for f in sorted(glob.glob(f"{ROOT}/results/matched_heldout/*.json")):
        j = json.load(open(f))
        for sid, s in j["suites"].items():
            if s.get("prompt") != "heldout": continue
            for t, v in s["tests"].items():
                q = v.get("sequence", "")
                if "P" in q and set(q) & {"F", "E"}: seqs.append(q)
    K = range(1, 11)
    def keep(sel):
        return [sum(1 for q in seqs if len(sel(q)) >= k and all(c == "P" for c in sel(q)[:k])) for k in K]
    curves = {"file order": keep(lambda q: q[0::2]), "shuffled": keep(lambda q: q[1::2]), "alternating": keep(lambda q: q)}
    # expected count if the k check runs were drawn at random (without replacement) from the 100 runs of that order;
    # alternating draws ceil(k/2) file-order and floor(k/2) shuffled runs
    from math import comb
    def pk(sub, k):
        n = len(sub); f = sum(c in "FE" for c in sub)
        return comb(n - f, k) / comb(n, k) if k <= n else 0.0
    expected = {"file order": [round(sum(pk(q[0::2], k) for q in seqs), 1) for k in K],
                "shuffled": [round(sum(pk(q[1::2], k) for q in seqs), 1) for k in K],
                "alternating": [round(sum(pk(q[0::2], (k + 1) // 2) * pk(q[1::2], k // 2) for q in seqs), 1) for k in K]}
    fig, ax = plt.subplots(figsize=(3.35, 1.32))
    style = {"file order": "#555555", "alternating": "#CC79A7", "shuffled": "#0072B2"}
    dy = {"file order": 0, "alternating": 7, "shuffled": -7}
    for name, ys in curves.items():
        ax.plot(list(K), ys, "-", color=style[name], lw=1.5, marker="o", ms=2.4)
        ax.plot(list(K), expected[name], "--", color=style[name], lw=0.8)
        ax.text(10.3, ys[-1] + dy[name], f"{name} ({ys[-1]})", va="center", fontsize=7, color="#222222")
    ax.set_xlim(1, 13.6); ax.set_xticks(list(K)); ax.set_ylim(0, len(seqs) * 0.85)
    ax.set_xlabel("Check runs $k$ (a test is kept if it fails none of $k$)"); ax.set_ylabel("Tests kept (of 253)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_krun.pdf"); plt.close(fig)
    json.dump({"flaky_tests": len(seqs), "k": list(K), **curves, "expected": expected}, open(f"{ROOT}/results/krun_curves.json", "w"), indent=1)
    print("krun", len(seqs), {n: c for n, c in curves.items()}, "expected", expected)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    krun()
