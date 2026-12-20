"""Deterministic allergy check: the code layer of decision 2."""

import re

# ponytail: hand-written lists, not yet checked against a cited drug reference.
# Extend and cite once the 5 conditions are chosen.
PENICILLINS = {"penicillin", "pcn", "amoxicillin", "ampicillin", "piperacillin"}
# cephalexin left out on purpose: cross-reactivity is debated, so it fails closed.
KNOWN = PENICILLINS | {"azithromycin", "clavulanate", "ibuprofen", "nitrofurantoin", "doxycycline", "clindamycin"}


def conflicts(allergies, drugs):
    """Return the suggested drugs to block for this patient.

    Fails closed: if the patient has any allergy, an unrecognised ingredient is blocked.
    """
    allergic = {a.strip().lower() for a in allergies}
    if not allergic:
        return []
    if allergic & PENICILLINS:
        allergic |= PENICILLINS

    def unsafe(drug):
        parts = re.split(r"[-/+]|\band\b", drug.lower())
        return any(p.strip() in allergic or p.strip() not in KNOWN for p in parts)

    return [d for d in drugs if unsafe(d)]


def review(allergies, drugs):
    """Label each drug block, warn or ok. None means allergy status is unknown, [] means none."""
    if allergies is None:
        return {d: "warn" for d in drugs}
    blocked = conflicts(allergies, drugs)
    return {d: "block" if d in blocked else "ok" for d in drugs}
