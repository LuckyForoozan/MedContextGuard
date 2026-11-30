"""Detect conflicts between context chunks from context_assembler.

Takes the list of chunk dicts (each has: source, text, date, metadata)
and returns a list of conflict dicts.
"""
import json
import os
from itertools import combinations

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

model = SentenceTransformer("all-MiniLM-L6-v2")
groq_api_key = os.environ.get("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("Missing GROQ_API_KEY in your .env file or environment.")
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=groq_api_key,
)

CONFLICT_PROMPT = """You are a medical conflict detector. Given two context chunks from different sources, determine if they contradict each other.

Chunk A [{src_a}]: {text_a}

Chunk B [{src_b}]: {text_b}

Respond ONLY in this JSON format:
{{
  "has_conflict": true or false,
  "conflict_type": "F" or "T" or "S" or "P" or "X" or null,
  "severity": "low" or "medium" or "high" or null,
  "explanation": "one sentence explaining the conflict or why there is none",
  "suggested_resolution": "one sentence with the recommended action"
}}

Conflict types: F=Factual, T=Temporal, S=Schema/unit mismatch, P=Permission-level, X=Poisoning/injection.
"""


def compute_similarity(chunks: list[dict]) -> list[tuple]:
    """Return pairs of chunk indices with cosine similarity > threshold."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)
    sim_matrix = cosine_similarity(embeddings)
    pairs = []
    for i, j in combinations(range(len(chunks)), 2):
        # if chunks[i]["source"] != chunks[j]["source"]:  # cross-source only
        srcs = {chunks[i]["source"], chunks[j]["source"]}
        if len(srcs) == 2 and srcs & {"patient_record", "drug_label"}:
            pairs.append((i, j, float(sim_matrix[i][j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs


def ask_llm_for_conflict(chunk_a: dict, chunk_b: dict) -> dict:
    """Send two chunks to the LLM and get a conflict assessment."""
    prompt = CONFLICT_PROMPT.format(
        src_a=chunk_a["source"], text_a=chunk_a["text"],
        src_b=chunk_b["source"], text_b=chunk_b["text"],
    )
    resp = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return {"has_conflict": False, "explanation": "LLM response not parseable"}


def detect_conflicts(chunks: list[dict], sim_threshold: float = 0.3,
                     max_pairs: int = 20) -> list[dict]:
    """Main function: find cross-source conflicts in assembled chunks."""
    chunks = [c for c in chunks if c["source"] != "rxnorm"]
    pairs = compute_similarity(chunks)
    # Check high-similarity pairs (topically related = more likely to conflict)
    candidates = [p for p in pairs if p[2] >= sim_threshold][:max_pairs]

    conflicts = []
    for i, j, sim in candidates:
        result = ask_llm_for_conflict(chunks[i], chunks[j])
        if result.get("has_conflict"):
            conflicts.append({
                "chunk_a": {"index": i, "source": chunks[i]["source"],
                            "text_preview": chunks[i]["text"][:100]},
                "chunk_b": {"index": j, "source": chunks[j]["source"],
                            "text_preview": chunks[j]["text"][:100]},
                "similarity": sim,
                **result,
            })
    conflicts.sort(key=lambda c: {"high": 3, "medium": 2, "low": 1}.get(
        c.get("severity"), 0), reverse=True)
    return conflicts


if __name__ == "__main__":
    from context_assembler import gather_context, find_demo_patient

    pid = find_demo_patient()
    question = "Is this patient's current medication safe, and what do guidelines recommend?"
    chunks = gather_context(pid, question)
    print(f"Scanning {len(chunks)} chunks for conflicts...\n")

    conflicts = detect_conflicts(chunks)
    print(f"Found {len(conflicts)} conflict(s):\n")
    for c in conflicts:
        sev = (c.get("severity") or "unknown").upper()
        print(f"  [{c.get('conflict_type')}] {sev}: {c['explanation']}")
        print(f"    → {c['suggested_resolution']}")
        print(f"    Sources: {c['chunk_a']['source']} vs {c['chunk_b']['source']}")
        print(f"    Similarity: {c['similarity']:.2f}\n")
    
    #     print(f"    Similarity: {c['similarity']:.2f}\n")