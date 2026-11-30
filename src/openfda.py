"""Download drug labels from openFDA and save them as JSON in data/drug_labels/."""
import json
import time
from pathlib import Path

import requests

URL = "https://api.fda.gov/drug/label.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "drug_labels"

DRUGS = [
    "warfarin", "aspirin", "penicillin V", "amoxicillin", "atorvastatin",
    "simvastatin", "metformin", "lisinopril", "amlodipine", "ibuprofen",
    "oxycodone", "remdesivir", "bevacizumab", "insulin glargine","naproxen","hydrochlorothiazide",
]

FIELDS = [
    "id", "effective_time", "openfda", "indications_and_usage", "dosage_and_administration",
    "contraindications", "warnings", "boxed_warning", "drug_interactions",
    "adverse_reactions", "pregnancy",
]


# def fetch_label(drug: str):
#     params = {"search": f'openfda.generic_name:"{drug}"', "limit": 1}
#     r = requests.get(URL, params=params, timeout=30)
#     if r.status_code == 404:  # no match
#         return None
#     r.raise_for_status()
#     results = r.json().get("results", [])
#     if not results:
#         return None
#     label = results[0]
#     return {k: label[k] for k in FIELDS if k in label}
def fetch_label(drug: str):
    params = {"search": f'openfda.generic_name:"{drug}"', "limit": 25}
    r = requests.get(URL, params=params, timeout=30)
    if r.status_code == 404:  # no match
        return None
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return None

    def single(label):
        names = [n.lower() for n in label.get("openfda", {}).get("generic_name", [])]
        return (bool(names)
                and all(" and " not in n and "," not in n and "/" not in n for n in names)
                and any(drug.lower() in n for n in names))

    label = next((l for l in results if single(l)), results[0])
    return {k: label[k] for k in FIELDS if k in label}

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for drug in DRUGS:
        try:
            label = fetch_label(drug)
        except requests.RequestException as e:
            print(f"[error] {drug}: {e}")
            continue
        if label is None:
            print(f"[missing] {drug}")
            continue
        path = OUT_DIR / f"{drug.lower().replace(' ', '_')}.json"
        path.write_text(json.dumps(label, indent=2), encoding="utf-8")
        print(f"[saved] {path.name}")
        time.sleep(0.5)  # stay under rate limits


if __name__ == "__main__":
    main()