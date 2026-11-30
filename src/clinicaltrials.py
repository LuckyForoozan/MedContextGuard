"""ClinicalTrials.gov source (free v2 API, no key needed).

Running this file downloads trials for our topics into data/clinicaltrials/trials.json.
search_trials() then works as the source used by the context assembler.
"""
import json
import time
from pathlib import Path

import requests

URL = "https://clinicaltrials.gov/api/v2/studies"
ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "data" / "clinicaltrials" / "trials.json"
PER_TOPIC = 15

TOPICS = {
    "hypertension": "hypertension blood pressure target",
    "diabetes": "type 2 diabetes HbA1c target",
    "statins": "statin primary prevention",
    "aspirin": "aspirin primary prevention cardiovascular",
    "opioids": "opioid acute pain prescribing",
    "vitamin_d": "vitamin D deficiency supplementation",
    "warfarin": "warfarin bleeding anticoagulation",
    "penicillin_allergy": "penicillin allergy",
    "remdesivir": "remdesivir COVID-19",
    "bevacizumab": "bevacizumab macular degeneration",
}


def _clean(study: dict, topic: str) -> dict:
    p = study.get("protocolSection", {})
    ident = p.get("identificationModule", {})
    status = p.get("statusModule", {})
    interventions = (p.get("armsInterventionsModule") or {}).get("interventions") or []
    outcomes = (p.get("outcomesModule") or {}).get("primaryOutcomes") or []
    return {
        "nct_id": ident.get("nctId"),
        "topic": topic,
        "title": ident.get("briefTitle", ""),
        "status": status.get("overallStatus", ""),
        "why_stopped": status.get("whyStopped", ""),
        "start_date": (status.get("startDateStruct") or {}).get("date", ""),
        "last_update": (status.get("lastUpdatePostDateStruct") or {}).get("date", ""),
        "has_results": bool(study.get("hasResults")),
        "conditions": (p.get("conditionsModule") or {}).get("conditions", []),
        "interventions": [i.get("name", "") for i in interventions],
        "primary_outcome": outcomes[0].get("measure", "") if outcomes else "",
        "summary": (p.get("descriptionModule") or {}).get("briefSummary", ""),
        "source": "clinicaltrials.gov",
    }


def download():
    all_trials, seen = [], set()
    for topic, query in TOPICS.items():
        try:
            r = requests.get(URL, params={"query.term": query, "pageSize": PER_TOPIC,
                                          "format": "json"}, timeout=30)
            r.raise_for_status()
            studies = r.json().get("studies", [])
        except requests.RequestException as e:
            print(f"[error] {topic}: {e}")
            continue
        count = 0
        for s in studies:
            t = _clean(s, topic)
            if t["nct_id"] and t["nct_id"] not in seen:
                seen.add(t["nct_id"])
                all_trials.append(t)
                count += 1
        print(f"[saved] {topic}: {count} trials")
        time.sleep(0.5)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(all_trials, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total: {len(all_trials)} trials -> {OUT_FILE}")


def search_trials(query: str, n: int = 3) -> list[dict]:
    """Simple keyword search over the downloaded trials (used by the assembler)."""
    if not OUT_FILE.exists():
        return []
    words = [w for w in query.lower().split() if len(w) > 3]
    scored = []
    for t in json.loads(OUT_FILE.read_text(encoding="utf-8")):
        haystack = " ".join([t["title"], t["summary"], " ".join(t["conditions"]),
                             " ".join(t["interventions"]), t["topic"]]).lower()
        score = sum(w in haystack for w in words)
        if score:
            scored.append((score, t))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in scored[:n]]


if __name__ == "__main__":
    download()
    for t in search_trials("remdesivir COVID-19", 2):
        print(f'- {t["nct_id"]} [{t["status"]}] {t["title"][:80]}')