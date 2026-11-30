"""MCP server that exposes the downloaded openFDA drug labels as tools.

Run as an MCP server:   python src/mcp_drug_server.py
Quick local test:       python src/mcp_drug_server.py test
"""
import json
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

LABEL_DIR = Path(__file__).resolve().parent.parent / "data" / "drug_labels"
SECTIONS = [
    "indications_and_usage", "dosage_and_administration", "contraindications",
    "warnings", "boxed_warning", "drug_interactions", "adverse_reactions", "pregnancy",
]
MAX_CHARS = 3000  # keep tool answers short enough for an LLM context window

mcp = FastMCP("drug-facts")


def _load(drug: str):
    path = LABEL_DIR / f"{drug.strip().lower().replace(' ', '_')}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _join(value) -> str:
    text = " ".join(value) if isinstance(value, list) else str(value)
    return text[:MAX_CHARS]


@mcp.tool()
def list_drugs() -> list[str]:
    """List the drugs available in the label database."""
    return sorted(p.stem for p in LABEL_DIR.glob("*.json"))


@mcp.tool()
def get_drug_label(drug: str, section: str = "warnings") -> dict:
    """Get one section of a drug label (e.g. warnings, contraindications, drug_interactions,
    dosage_and_administration, boxed_warning, pregnancy). Includes the label date and source."""
    label = _load(drug)
    if label is None:
        return {"error": f"Drug '{drug}' not found", "available": list_drugs()}
    if section not in SECTIONS:
        return {"error": f"Unknown section '{section}'", "sections": SECTIONS}
    if section not in label:
        return {"drug": drug, "section": section, "text": "", "note": "Section not in this label"}
    return {
        "drug": drug,
        "section": section,
        "text": _join(label[section]),
        "label_date": label.get("effective_time", ""),  # YYYYMMDD, useful for recency-wins
        "source": "openFDA drug label",
    }


@mcp.tool()
def check_interaction(drug_a: str, drug_b: str) -> dict:
    """Check whether drug_a's label mentions drug_b in its interactions or warnings."""
    label = _load(drug_a)
    if label is None:
        return {"error": f"Drug '{drug_a}' not found", "available": list_drugs()}
    mentions = []
    for section in ("drug_interactions", "warnings", "contraindications"):
        # text = _join(label.get(section, ""))
        value = label.get(section, "")
        text = " ".join(value) if isinstance(value, list) else str(value)
        if drug_b.lower() in text.lower():
            mentions.append(section)
    return {
        "drug_a": drug_a,
        "drug_b": drug_b,
        "mentioned_in": mentions,
        "interaction_flagged": bool(mentions),
        "label_date": label.get("effective_time", ""),
        "source": "openFDA drug label",
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        print("Drugs:", list_drugs())
        print(json.dumps(get_drug_label("warfarin", "drug_interactions"), indent=2)[:800])
        print(json.dumps(check_interaction("warfarin", "aspirin"), indent=2))
    else:
        mcp.run()  # stdio transport