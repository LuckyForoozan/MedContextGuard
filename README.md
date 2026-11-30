# MedContextGuard

Cross-source context conflict detection and resolution for LLM pipelines in healthcare.

Streamlit App

**Live demo**: https://medcontextguard-main.streamlit.app/

(Research demo, not medical advice. All patients are synthetic (Synthea). The system has had no clinical validation.)

## What it does
1. Collects context for a medical question from five sources: patient history, two MCP drug servers, PubMed abstracts and clinical trials.
2. Scans every chunk for prompt injection and poisoning before it reaches the LLM.
3. Detects contradictions between sources (factual, temporal, unit, permission, injection) with an LLM judge plus rule checks.
4. Resolves them with a policy (recency wins, source priority, or escalate to a clinician) and scores the quality of the final context.
5. Sends the clean context to the LLM and compares its answers with and without this guard layer.

## Architecture
<img width="1746" height="1408" alt="architecture" src="https://github.com/user-attachments/assets/65d00399-5d22-45e6-9ffe-f225c6ce2dc4" />

## Technologies used
Area	Technologies
Language	Python
LLM	Groq API (openai/gpt-oss-20b) through the OpenAI Python SDK
Context protocol	Model Context Protocol (MCP), Python SDK (mcp<2)
Retrieval	ChromaDB (vector database), Sentence-Transformers (all-MiniLM-L6-v2)
Data sources	Synthea (synthetic patients, Java), openFDA drug labels, PubMed E-utilities, RxNorm (RxNav), ClinicalTrials.gov API v2
Analysis	scikit-learn, pandas, NumPy
App	Streamlit, Streamlit Community Cloud
Tooling	Git and GitHub, python-dotenv, Matplotlib, requests
