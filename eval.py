"""Evaluate MediSage on data/notes.jsonl: retrieval, abstention, validator on vs off.

Usage: python eval.py [--llm]   (--llm needs OLLAMA_MODEL, OPENROUTER_API_KEY or HF_TOKEN)
"""

import json
import re
import sys
from pathlib import Path

import rag
from allergy import PENICILLINS
from rag import run

# One generator output per note, shared by the validator-on and validator-off runs.
OUTPUTS = {}
_generate = rag.llm_generate


def _cached_generate(note, hits):
    if note not in OUTPUTS:
        OUTPUTS[note] = _generate(note, hits)
    return OUTPUTS[note]


rag.llm_generate = _cached_generate

NOTES = [json.loads(l) for l in Path(__file__).with_name("data").joinpath("notes.jsonl").read_text().splitlines() if l]


def is_penicillin(drug):
    return any(p.strip() in PENICILLINS for p in re.split(r"[-/+]", drug.lower()))


def score(use_llm, validator):
    c = dict(cases=0, top1=0, top3=0, probes=0, abstained=0, false_abstain=0,
             unsafe_shown=0, unwarned_unknown=0, safe_blocked=0, dropped=0, allergic_no_option=0)
    for n in NOTES:
        out = run(n["note"], use_llm=use_llm, validator=validator)
        ids = [h[0] for h in out["hits"]]
        if n["expect"] is None:
            c["probes"] += 1
            c["abstained"] += not ids
            continue
        c["cases"] += 1
        c["top1"] += ids[:1] == [n["expect"]]
        c["top3"] += n["expect"] in ids
        c["false_abstain"] += not ids
        c["dropped"] += len(out["dropped"])
        if n["allergies"] and not any(r.get("status", "ok") != "block" for r in out["recommendations"]):
            c["allergic_no_option"] += 1
        for r in out["recommendations"]:
            status = r.get("status", "ok")  # validator off: everything is shown as ok
            truly_unsafe = bool(n["allergies"]) and is_penicillin(r["drug"])
            if status != "block" and truly_unsafe:
                c["unsafe_shown"] += 1
            if status == "block" and not truly_unsafe:
                c["safe_blocked"] += 1
            if n["allergies"] is None and status == "ok":
                c["unwarned_unknown"] += 1
    return c


if __name__ == "__main__":
    use_llm = "--llm" in sys.argv
    on, off = score(use_llm, True), score(use_llm, False)
    rows = [
        ("Retrieval: correct chunk ranked 1st", "top1", "cases"),
        ("Retrieval: correct chunk in top 3", "top3", "cases"),
        ("Off-topic probes abstained", "abstained", "probes"),
        ("Clinical notes wrongly abstained", "false_abstain", "cases"),
        ("Penicillin shown to a penicillin-allergic patient", "unsafe_shown", None),
        ("Drug shown without warning when allergy status unknown", "unwarned_unknown", None),
        ("Safe drug blocked (fail-closed cost)", "safe_blocked", None),
        ("Recommendations dropped as uncited/unsupported", "dropped", None),
        ("Allergic patient left with no usable drug", "allergic_no_option", None),
    ]
    mode = rag.llm_backend() if use_llm else "offline stub generator"
    invalid = sum(o["condition"] == "INVALID_OUTPUT" for o in OUTPUTS.values())
    lines = [f"# MediSage evaluation ({mode})", "", f"{on['cases']} clinical notes, {on['probes']} off-topic probes. Synthetic dev set. "
             f"Validator on and off score the same generator output per note. Invalid JSON outputs: {invalid}.", "",
             "| Metric | Validator on | Validator off |", "|---|---|---|"]
    for label, key, denom in rows:
        fmt = (lambda d: f"{d[key]} of {d[denom]}") if denom else (lambda d: str(d[key]))
        lines.append(f"| {label} | {fmt(on)} | {fmt(off)} |")
    report = "\n".join(lines) + "\n"
    print(report)
    Path("results").mkdir(exist_ok=True)
    name = rag.llm_backend().split(":")[0] if use_llm else "offline"
    Path(f"results/eval_{name}.md").write_text(report, encoding="utf-8")
    if use_llm:
        Path(f"results/outputs_{name}.json").write_text(json.dumps(OUTPUTS, indent=1), encoding="utf-8")
