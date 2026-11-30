"""Download PubMed abstracts via NCBI E-utilities and save them to data/pubmed/abstracts.json."""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "pubmed"
PER_TOPIC = 20

TOPICS = {
    "hypertension": "hypertension blood pressure target guideline",
    "diabetes": "type 2 diabetes HbA1c target guideline",
    "mammography": "breast cancer screening mammography guideline",
    "statins": "statin primary prevention guideline",
    "aspirin": "aspirin primary prevention cardiovascular guideline",
    "opioids": "opioid prescribing guideline acute pain",
    "vitamin_d": "vitamin D deficiency threshold guideline",
    "warfarin": "warfarin dosing drug interaction",
    "penicillin_allergy": "penicillin allergy guideline",
    "remdesivir": "remdesivir COVID-19 hospitalized",
}


def search_ids(query: str, n: int):
    params = {"db": "pubmed", "term": f"{query} AND hasabstract", "retmax": n,
              "retmode": "json", "sort": "relevance"}
    r = requests.get(f"{BASE}/esearch.fcgi", params=params, timeout=30)
    r.raise_for_status()
    return r.json()["esearchresult"]["idlist"]


def fetch_articles(ids, topic: str):
    params = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
    r = requests.get(f"{BASE}/efetch.fcgi", params=params, timeout=60)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    articles = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        abstract = " ".join("".join(t.itertext()) for t in art.findall(".//Abstract/AbstractText"))
        year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
        if abstract:
            articles.append({"pmid": pmid, "topic": topic, "title": title,
                             "year": year, "abstract": abstract})
    return articles


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_articles = []
    for topic, query in TOPICS.items():
        try:
            ids = search_ids(query, PER_TOPIC)
            if not ids:
                print(f"[missing] {topic}")
                continue
            articles = fetch_articles(ids, topic)
            all_articles.extend(articles)
            print(f"[saved] {topic}: {len(articles)} abstracts")
        except requests.RequestException as e:
            print(f"[error] {topic}: {e}")
        time.sleep(0.5)  # NCBI allows ~3 requests/second without an API key
    path = OUT_DIR / "abstracts.json"
    path.write_text(json.dumps(all_articles, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total: {len(all_articles)} abstracts -> {path}")


if __name__ == "__main__":
    main()