"""Render result charts to docs/. Run from the repo root: python docs/charts.py (needs matplotlib)."""

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rag import CHUNKS, FLOOR, bm25  # noqa: E402

ON, OFF, TEXT, MUTED = "#257de0", "#f47230", "#191919", "#666666"  # dataviz default slots 1-2
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": TEXT,
                     "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})

SAFETY = ["Penicillin shown to a penicillin-allergic patient",
          "Drug shown without warning when allergy status unknown",
          "Safe drug blocked (fail-closed cost)",
          "Recommendations dropped as uncited/unsupported",
          "Allergic patient left with no usable drug"]


def read_table(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| (.+?) \| (\d+)(?: of \d+)? \| (\d+)(?: of \d+)? \|", line)
        if m:
            rows[m[1]] = (int(m[2]), int(m[3]))
    title = path.read_text(encoding="utf-8").splitlines()[0].split("(", 1)[1].rstrip(")")
    return title, rows


def safety_chart():
    files = sorted((ROOT / "results").glob("eval_*.md"))
    fig, axes = plt.subplots(len(files), 1, figsize=(8, 2.4 * len(files) + 0.6), squeeze=False, sharex=True)
    for ax, f in zip(axes[:, 0], files):
        title, rows = read_table(f)
        y = range(len(SAFETY))
        on = [rows[k][0] for k in SAFETY]
        off = [rows[k][1] for k in SAFETY]
        ax.barh([i - 0.19 for i in y], on, height=0.36, color=ON, label="Validator on")
        ax.barh([i + 0.19 for i in y], off, height=0.36, color=OFF, label="Validator off")
        for i, (a, b) in enumerate(zip(on, off)):
            ax.text(a + 0.08, i - 0.19, str(a), va="center", fontsize=9)
            ax.text(b + 0.08, i + 0.19, str(b), va="center", fontsize=9)
        ax.set_yticks(list(y), SAFETY)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    top = max(v for f in files for k, pair in read_table(f)[1].items() if k in SAFETY for v in pair)
    axes[0, 0].set_xlim(0, top + 1)
    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.suptitle("Safety and usefulness counts per run, validator on vs off (lower is better)", x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "safety.png", dpi=150)


def retrieval_chart():
    notes = [json.loads(l) for l in (ROOT / "data" / "notes.jsonl").read_text().splitlines() if l]
    docs = [c["title"] + " " + c["text"] for c in CHUNKS]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for group, color, label in ((True, ON, "Clinical notes"), (False, OFF, "Off-topic probes")):
        pts = [(n["id"], max(bm25(n["note"], docs))) for n in notes if (n["expect"] is not None) == group]
        ax.scatter([s for _, s in pts], [label] * len(pts), s=60, color=color, edgecolors="white", linewidths=2, zorder=3)
        lo, hi = min(s for _, s in pts), max(s for _, s in pts)
        ax.annotate(f"{len(pts)} notes, {lo:.1f}–{hi:.1f}", (hi, label), xytext=(-20, -20),
                    textcoords="offset points", fontsize=9, color=MUTED)
    ax.axvline(FLOOR, color=MUTED, linestyle="--", linewidth=1.5)
    ax.text(FLOOR + 0.2, 1.35, f"abstain below {FLOOR}", color=MUTED, fontsize=9)
    ax.set_xlabel("Best BM25 score against the guideline corpus")
    ax.set_ylim(-0.6, 1.6)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Retrieval: clinical notes vs off-topic probes (synthetic dev set)", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "retrieval_scores.png", dpi=150)


if __name__ == "__main__":
    safety_chart()
    retrieval_chart()
    print("wrote docs/safety.png, docs/retrieval_scores.png")
