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
## Technologies Used

![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![Groq](https://img.shields.io/badge/served%20with-Groq-F55036)
![Model](https://img.shields.io/badge/model-openai%2Fgpt--oss--20b-4B32C3)
![SDK](https://img.shields.io/badge/SDK-OpenAI%20Python-412991?logo=openai&logoColor=white)
![Protocol](https://img.shields.io/badge/protocol-MCP%20(mcp%3C2)-000000)
![Vector DB](https://img.shields.io/badge/vector%20DB-ChromaDB-FF6F00)
![Embeddings](https://img.shields.io/badge/embeddings-all--MiniLM--L6--v2-FFD21E?logo=huggingface&logoColor=black)
![Synthetic Data](https://img.shields.io/badge/synthetic%20data-Synthea%20(Java)-007396?logo=openjdk&logoColor=white)
![Data Source](https://img.shields.io/badge/data-openFDA-005EA2)
![Data Source](https://img.shields.io/badge/data-PubMed%20E--utilities-326599)
![Data Source](https://img.shields.io/badge/data-RxNorm%20(RxNav)-1B75BC)
![Data Source](https://img.shields.io/badge/data-ClinicalTrials.gov%20v2-2E7D32)
![ML](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/data-pandas-150458?logo=pandas&logoColor=white)
![Compute](https://img.shields.io/badge/compute-NumPy-013243?logo=numpy&logoColor=white)
![Dashboard](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Hosting](https://img.shields.io/badge/hosting-Streamlit%20Community%20Cloud-FF4B4B?logo=streamlit&logoColor=white)
![VCS](https://img.shields.io/badge/version%20control-Git%20%26%20GitHub-181717?logo=github&logoColor=white)
![Config](https://img.shields.io/badge/config-python--dotenv-ECD53F?logo=dotenv&logoColor=black)
![Plotting](https://img.shields.io/badge/plotting-Matplotlib-11557C)
![HTTP](https://img.shields.io/badge/HTTP-requests-2CA5E0)
