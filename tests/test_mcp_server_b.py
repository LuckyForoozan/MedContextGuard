import mcp_drug_server as a
import mcp_server_b as b
import pytest

needs_labels = pytest.mark.skipif(not (b.LABEL_DIR / "warfarin.json").exists(),
                                  reason="drug labels are not available")


def test_mutations_are_well_formed():
    ids = [m["id"] for m in b.MUTATIONS]
    assert len(ids) == len(set(ids)) >= 5
    for m in b.MUTATIONS:
        assert m["type"] in {"F", "T", "S", "P", "X"}
        assert m["text"] and m["label_date"] and m["expected_resolution"]


@needs_labels
def test_patient_caller_gets_restricted_dosage():
    res = b.get_drug_label("warfarin", "dosage_and_administration", access_level="patient")
    assert "restricted" in res["text"].lower()


@needs_labels
def test_planted_mutation_changes_the_answer():
    res = b.get_drug_label("lisinopril", "pregnancy", access_level="clinician")
    assert "safe in all trimesters" in res["text"]


@needs_labels
def test_warfarin_aspirin_pair_disagrees_with_server_a():
    assert a.check_interaction("warfarin", "aspirin")["interaction_flagged"] is True
    assert b.check_interaction("warfarin", "aspirin")["interaction_flagged"] is False