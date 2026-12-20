from allergy import conflicts, review


def test_pcn_allergy_blocks_amoxicillin():
    assert conflicts(["PCN"], ["Amoxicillin"]) == ["Amoxicillin"]


def test_no_allergies_blocks_nothing():
    assert conflicts([], ["amoxicillin"]) == []


def test_other_class_is_not_blocked():
    assert conflicts(["penicillin"], ["azithromycin"]) == []


def test_unlisted_drug_still_blocked_by_exact_name():
    assert conflicts(["ibuprofen"], ["Ibuprofen"]) == ["Ibuprofen"]


def test_combination_containing_penicillin_is_blocked():
    assert conflicts(["PCN"], ["amoxicillin-clavulanate"]) == ["amoxicillin-clavulanate"]


def test_unrecognised_drug_is_blocked_when_patient_has_allergy():
    assert conflicts(["PCN"], ["Augmentin", "azithromycin"]) == ["Augmentin"]


def test_unknown_allergy_status_warns():
    assert review(None, ["amoxicillin"]) == {"amoxicillin": "warn"}


def test_confirmed_no_allergies_is_ok():
    assert review([], ["amoxicillin"]) == {"amoxicillin": "ok"}


def test_reported_allergy_blocks_only_the_clashing_drug():
    assert review(["PCN"], ["amoxicillin", "azithromycin"]) == {"amoxicillin": "block", "azithromycin": "ok"}
