"""RxNorm source (free NLM RxNav API, no key needed).

Normalizes drug names (e.g. "Simvastatin 10 MG Oral Tablet" -> ingredient "simvastatin"),
returns the RxNorm status (Active / Obsolete / Remapped) and ATC drug classes.
Running this file saves results for the label drugs to data/rxnorm/drugs.json.
"""
import json
import time
from pathlib import Path

import requests

BASE = "https://rxnav.nlm.nih.gov/REST"
ROOT = Path(__file__).resolve().parent.parent
LABEL_DIR = ROOT / "data" / "drug_labels"
OUT_FILE = ROOT / "data" / "rxnorm" / "drugs.json"


def _get(path: str, **params) -> dict:
    r = requests.get(f"{BASE}/{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def find_rxcui(name: str):
    """Find the best-matching RxCUI for a drug name or product string."""
    data = _get("rxcui.json", name=name, search=2)
    ids = (data.get("idGroup") or {}).get("rxnormId") or []
    if ids:
        return ids[0]
    data = _get("approximateTerm.json", term=name, maxEntries=1)
    cands = (data.get("approximateGroup") or {}).get("candidate") or []
    return cands[0]["rxcui"] if cands else None


def get_ingredient(rxcui: str):
    """Map any RxNorm concept (e.g. a tablet) to its ingredient concept."""
    data = _get(f"rxcui/{rxcui}/related.json", tty="IN")
    for group in (data.get("relatedGroup") or {}).get("conceptGroup") or []:
        for prop in group.get("conceptProperties") or []:
            return {"rxcui": prop["rxcui"], "name": prop["name"]}
    props = (_get(f"rxcui/{rxcui}/properties.json").get("properties")) or {}
    if props.get("tty") == "IN":
        return {"rxcui": props["rxcui"], "name": props["name"]}
    return None


def get_status(rxcui: str) -> str:
    data = _get(f"rxcui/{rxcui}/historystatus.json")
    meta = (data.get("rxcuiStatusHistory") or {}).get("metaData") or {}
    return meta.get("status", "Unknown")


def get_atc_classes(rxcui: str) -> list[str]:
    data = _get("rxclass/class/byRxcui.json", rxcui=rxcui, relaSource="ATC")
    items = (data.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo") or []
    names = {i["rxclassMinConceptItem"]["className"] for i in items
            if "rxclassMinConceptItem" in i
            and "combination" not in i["rxclassMinConceptItem"]["className"].lower()}   
    # names = {i["rxclassMinConceptItem"]["className"] for i in items if "rxclassMinConceptItem" in i}
    return sorted(names)


def normalize(name: str) -> dict:
    """Full lookup: name -> ingredient, status, ATC classes."""
    rxcui = find_rxcui(name)
    if rxcui is None:
        return {"query": name, "found": False}
    ingredient = get_ingredient(rxcui) or {"rxcui": rxcui, "name": name}
    return {
        "query": name,
        "found": True,
        "rxcui": rxcui,
        "ingredient": ingredient["name"].lower(),
        "ingredient_rxcui": ingredient["rxcui"],
        "status": get_status(ingredient["rxcui"]),
        "atc_classes": get_atc_classes(ingredient["rxcui"]),
        "source": "RxNorm (NLM RxNav)",
    }


def main():
    drugs = sorted(p.stem.replace("_", " ") for p in LABEL_DIR.glob("*.json"))
    results = []
    for drug in drugs:
        try:
            info = normalize(drug)
        except requests.RequestException as e:
            print(f"[error] {drug}: {e}")
            continue
        results.append(info)
        if info["found"]:
            print(f'[saved] {drug}: {info["ingredient"]} | {info["status"]} | '
                  f'{len(info["atc_classes"])} ATC classes')
        else:
            print(f"[missing] {drug}")
        time.sleep(0.3)  # RxNav allows up to 20 requests/second; be polite
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} drugs -> {OUT_FILE}")
    print("\nExample:", normalize("Simvastatin 10 MG Oral Tablet"))


if __name__ == "__main__":
    main()