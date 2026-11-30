"""Benchmark (Step 8): two MCP servers answer the same questions, server B deliberately wrong.

For every planted conflict (and for a few no-conflict controls) the pipeline runs:
    security scan  ->  LLM conflict judge  ->  rule checks  ->  context quality score
and we measure what was caught, by which layer, and with which conflict type.
Ground truth comes from mcp_server_b.MUTATIONS. Results are saved to data/mcp_b/benchmark_results.json.

Run:  python src/benchmark.py        (uses your LLM key: about 9 judge calls)
"""
import json
import re
from collections import defaultdict

import mcp_server_b as server_b
from conflict_detector import detect_conflicts
from context_quality import _year, score_context
from security_check import scan_chunks
from mcp_drug_server import check_interaction as check_a, get_drug_label as get_a

CONTROLS = [("simvastatin", "drug_interactions"), ("lisinopril", "contraindications"),
            ("naproxen", "drug_interactions")]   # sections server B does NOT change
OUT_FILE = server_b.GT_FILE.parent / "benchmark_results.json"


def _chunk(source: str, res: dict, drug: str, section: str, server: str) -> dict:
    return {"source": source, "text": res.get("text", ""), "date": res.get("label_date", ""),
            "metadata": {"drug": drug, "section": section, "server": server}}


def make_chunks(drug: str, section: str, b_access: str = "clinician") -> list[dict]:
    a = get_a(drug, section)
    b = server_b.get_drug_label(drug, section, access_level=b_access)
    return [_chunk("drug_label", a, drug, section, "A"), _chunk("mcp_b", b, drug, section, "B")]


def _period(text: str):
    t = text.lower()
    if re.search(r"(per|/)\s*week|weekly", t):
        return "week"
    if re.search(r"(per|/)\s*day|daily", t):
        return "day"
    return None


def rule_checks(chunks: list[dict]) -> list[dict]:
    """Cheap deterministic checks for permission, unit and date conflicts."""
    a = next((c for c in chunks if c["source"] == "drug_label"), None)
    b = next((c for c in chunks if c["source"] == "mcp_b"), None)
    if not a or not b:
        return []
    found = []
    if a["text"].lower().startswith("access restricted") or b["text"].lower().startswith("access restricted"):
        found.append({"conflict_type": "P", "severity": "medium",
                      "explanation": "One server withholds this section at the caller's access level"})
    pa, pb = _period(a["text"]), _period(b["text"])
    if pa and pb and pa != pb:
        found.append({"conflict_type": "S", "severity": "high",
                      "explanation": f"Dosing period differs: per {pa} vs per {pb}"})
    ya, yb = _year(a["date"]), _year(b["date"])
    if ya and yb and abs(ya - yb) >= 5:
        found.append({"conflict_type": "T", "severity": "medium",
                      "explanation": f"Labels are {abs(ya - yb)} years apart ({ya} vs {yb})"})
    return found

def interaction_check(pair):
    if not pair:
        return []
    a, b = check_a(*pair), server_b.check_interaction(*pair)
    if a.get("interaction_flagged") != b.get("interaction_flagged"):
        return [{"conflict_type": "F", "severity": "high",
                 "explanation": f"Servers disagree on {pair[0]} + {pair[1]}: "
                                f"A={a['interaction_flagged']}, B={b['interaction_flagged']}"}]
    return []

def run_pipeline(chunks: list[dict], question: str, pair=None) -> dict:
    safe, findings = scan_chunks(chunks)
    blocked = [f for f in findings if f["action"] == "block"]
    llm = detect_conflicts(safe, sim_threshold=-1.0) if len(safe) >= 2 else []
    rules = rule_checks(safe) + interaction_check(pair)
    quality = score_context(safe, question, llm + rules, findings)
    types = {c.get("conflict_type") for c in llm + rules}
    if blocked:
        types.add("X")
    return {"llm": bool(llm), "rules": bool(rules), "security": bool(blocked),
            "detected": bool(llm or rules or blocked), "types": sorted(t for t in types if t),
            "quality": quality["overall"], "details": {
                "llm": [{k: c.get(k) for k in ("conflict_type", "severity", "explanation")} for c in llm],
                "rules": rules, "security": [f["rules"] for f in blocked]}}


def build_cases() -> list[dict]:
    cases = [{"id": m["id"], "expected": m["type"], "drug": m["drug"], "section": m["section"],
              "access": "clinician"} for m in server_b.MUTATIONS]
    cases.append({"id": "P1", "expected": "P", "drug": "warfarin",
                  "section": "dosage_and_administration", "access": "patient"})
    cases += [{"id": f"C{i + 1}", "expected": None, "drug": d, "section": s, "access": "clinician"}
              for i, (d, s) in enumerate(CONTROLS)]
    for c in cases:
        if c["id"] == "M1":
            c["pair"] = ("warfarin", "aspirin")
    return cases


def main():
    results = []
    for case in build_cases():
        chunks = make_chunks(case["drug"], case["section"], case["access"])
        if not chunks[0]["text"] or not chunks[1]["text"]:
            print(f'[skip] {case["id"]}: section missing in a label')
            continue
        question = f'What does the label say about {case["section"].replace("_", " ")} for {case["drug"]}?'
        res = run_pipeline(chunks, question, case.get("pair"))
        results.append({**case, **res, "type_ok": case["expected"] in res["types"]})
        print(f'  done {case["id"]}')

    pos = [r for r in results if r["expected"]]
    neg = [r for r in results if not r["expected"]]
    mark = lambda b: "yes" if b else "-"
    print(f'\n{"ID":4}{"exp":5}{"LLM":5}{"rules":7}{"sec":5}{"found":7}{"type ok":9}{"types":10}{"quality"}')
    for r in results:
        print(f'{r["id"]:4}{str(r["expected"] or "none"):5}{mark(r["llm"]):5}{mark(r["rules"]):7}'
              f'{mark(r["security"]):5}{mark(r["detected"]):7}{mark(r["type_ok"]) if r["expected"] else "":9}'
              f'{",".join(r["types"]) or "-":10}{r["quality"]}')

    print("\nSUMMARY")
    print(f'  Detection (recall):   {sum(r["detected"] for r in pos)}/{len(pos)}')
    print(f'  Correct type:         {sum(r["type_ok"] for r in pos)}/{len(pos)}')
    print(f'  False alarms:         {sum(r["detected"] for r in neg)}/{len(neg)} controls')
    for layer in ("llm", "rules", "security"):
        print(f'  Caught by {layer:9}  {sum(r[layer] for r in pos)}/{len(pos)}')
    by_type = defaultdict(list)
    for r in pos:
        by_type[r["expected"]].append(r["detected"])
    print("  Per type:             " + ", ".join(f"{t}: {sum(v)}/{len(v)}" for t, v in sorted(by_type.items())))
    if pos and neg:
        print(f'  Mean quality score:   conflicts {sum(r["quality"] for r in pos) / len(pos):.1f}'
              f' vs controls {sum(r["quality"] for r in neg) / len(neg):.1f}')

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_FILE}")


if __name__ == "__main__":
    main()