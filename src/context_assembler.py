"""Collect context from all 5 sources and assemble ONE prompt.

Sources:  patient_record (Synthea) | drug_label (MCP drug server) | pubmed (ChromaDB)
Every chunk is a dict with source, text, date and metadata, so that the conflict
detector (Step 4) can compare chunks later.
"""
import json
from itertools import combinations
from pathlib import Path

import patient_loader
from build_vectordb import search as search_pubmed
from clinicaltrials import search_trials
from mcp_drug_server import check_interaction, get_drug_label, list_drugs

RXNORM_FILE = Path(__file__).resolve().parent.parent / "data" / "rxnorm" / "drugs.json"

DRUG_SECTIONS = ["warnings", "contraindications", "drug_interactions"]
MAX_CHUNK_CHARS = 1200


def _short(text: str) -> str:
    return text[:MAX_CHUNK_CHARS]


def _known_drugs_in(text: str) -> list[str]:
    text = text.lower()
    return [d for d in list_drugs() if d.replace("_", " ") in text]

def _rxnorm_lookup() -> dict:
    if not RXNORM_FILE.exists():
        return {}
    data = json.loads(RXNORM_FILE.read_text(encoding="utf-8"))
    return {d["ingredient"]: d for d in data if d.get("found")}

def gather_context(patient_id: str, question: str, n_papers: int = 4) -> list[dict]:
    chunks = []

    # Layer 1: user history (Synthea)
    rec = patient_loader.get_patient(patient_id)
    chunks.append({"source": "patient_record", "text": patient_loader.to_text(rec),
                   "date": "", "metadata": {"patient_id": patient_id}})

    # Layer 2: drug facts (MCP drug server) for the patient's drugs and drugs in the question
    drugs = set(_known_drugs_in(" ".join(rec["medications"])) + _known_drugs_in(question))
    for drug in sorted(drugs):
        for section in DRUG_SECTIONS:
            res = get_drug_label(drug, section)
            if res.get("text"):
                chunks.append({"source": "drug_label", "text": _short(res["text"]),
                               "date": res.get("label_date", ""),
                               "metadata": {"drug": drug, "section": section}})
    for a, b in combinations(sorted(drugs), 2):
        res = check_interaction(a, b)
        if res.get("interaction_flagged"):
            chunks.append({"source": "drug_label",
                           "text": f"Label of {a} mentions {b} in: {', '.join(res['mentioned_in'])}",
                           "date": res.get("label_date", ""),
                           "metadata": {"drug": a, "other_drug": b, "section": "interaction_check"}})
    key = ("hypertension", "diabetes", "hyperlipidemia", "arthritis")
    conds = [c.split(" (")[0] for c in rec["conditions"] if any(k in c.lower() for k in key)]
    focus = " ".join(sorted(d.replace("_", " ") for d in drugs) + conds) or question
    # Layer 3: guidelines and research (vector DB of PubMed abstracts), one search per drug/condition
    seen_pmids = set()
    for q in [d.replace("_", " ") for d in sorted(drugs)] + conds:
        for hit in search_pubmed(q, 2):
            m = hit["metadata"]
            if m["pmid"] in seen_pmids:
                continue
            seen_pmids.add(m["pmid"])
            chunks.append({"source": "pubmed", "text": _short(hit["text"]),
                           "date": str(m.get("year", "")),
                           "metadata": {"pmid": m.get("pmid"), "topic": m.get("topic")}})
    # Layer 4: drug normalization (RxNorm)
    rx = _rxnorm_lookup()
    for drug in sorted(drugs):
        info = rx.get(drug.replace("_", " "))
        if info:
            classes = ", ".join(info["atc_classes"]) or "none listed"
            chunks.append({"source": "rxnorm",
                           "text": f'{info["ingredient"]} (RxCUI {info["ingredient_rxcui"]}): '
                                   f'status {info["status"]}; ATC classes: {classes}',
                           "date": "", "metadata": {"drug": drug}})

    # Layer 5: clinical trials (ClinicalTrials.gov), one search per drug
    seen = set()
    for drug in sorted(drugs):
        for t in search_trials(drug.replace("_", " "), 1):
            if t["nct_id"] in seen:
                continue
            seen.add(t["nct_id"])
            text = f'{t["nct_id"]} [{t["status"]}] {t["title"]}. Primary outcome: {t["primary_outcome"]}'
            if t["why_stopped"]:
                text += f'. Why stopped: {t["why_stopped"]}'
            chunks.append({"source": "clinicaltrials", "text": _short(text),
                           "date": t["last_update"], "metadata": {"nct_id": t["nct_id"]}})
    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    titles = {"patient_record": "PATIENT HISTORY", "drug_label": "DRUG FACTS (drug labels)",
              "rxnorm": "DRUG NORMALIZATION (RxNorm)",
              "pubmed": "GUIDELINES AND RESEARCH (PubMed)",
              "clinicaltrials": "CLINICAL TRIALS (ClinicalTrials.gov)"}
    parts = ["You are a careful clinical assistant. Use only the context below. "
             "If sources disagree, say so explicitly.\n"]
    for source, title in titles.items():
        items = [c for c in chunks if c["source"] == source]
        if not items:
            continue
        parts.append(f"=== {title} ===")
        for i, c in enumerate(items, 1):
            date = f' (date: {c["date"]})' if c["date"] else ""
            parts.append(f'[{source} {i}]{date} {c["text"]}')
        parts.append("")
    parts.append(f"QUESTION: {question}")
    return "\n".join(parts)


def find_demo_patient() -> str:
    """First adult patient who takes at least one drug that exists in our label database."""
    for pid in patient_loader.list_patients():
        rec = patient_loader.get_patient(pid)
        if rec["age"] >= 18 and _known_drugs_in(" ".join(rec["medications"])):
            return pid
    return patient_loader.list_patients()[0]


if __name__ == "__main__":
    pid = find_demo_patient()
    question = "Is this patient's current medication safe, and what do guidelines recommend?"
    chunks = gather_context(pid, question)
    print(f"{len(chunks)} chunks collected "
          f"({', '.join(sorted({c['source'] for c in chunks}))})\n")
    print(build_prompt(question, chunks))
    