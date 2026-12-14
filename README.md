# University Academic & Hostel Policy Advisor

A Retrieval-Augmented Generation (RAG) system built with Python, Sentence Transformers, ChromaDB, and the Google Gemini API. It answers student queries strictly from the 50-page `mirai_academic_and_hostel_handbook_50p.pdf` handbook.

## RAG Architecture & Workflow

```mermaid
flowchart LR
    PDF["mirai_academic_and_hostel_handbook_50p.pdf (50 Pages)"] --> Ingest["ingestion.py (pypdf)"]
    Ingest --> Chunk["chunking.py (1000 chars, 200 overlap)"]
    Chunk --> Embed["SentenceTransformer (all-MiniLM-L6-v2)"]
    Embed --> DB["ChromaDB (chroma_db/)"]
    Query["User Question"] --> QEmbed["Query Embedding"]
    QEmbed --> DB
    DB --> Context["Top-6 Relevant Chunks"]
    Context --> LLM["Google Gemini API (Strict Grounding)"]
    LLM --> Output["Answer + Verified Page Sources / [not found]"]
```

## Project Structure

```text
Biweekly_GENAI_2/
├── data/
│   └── mirai_academic_and_hostel_handbook_50p.pdf
├── chroma_db/
├── outputs/
├── screenshots/
├── ingestion.py
├── chunking.py
├── vector_store.py
├── rag.py
├── main.py
├── test_assessment.py
├── requirements.txt
├── .env.example
├── .gitignore
├── SUBMISSION.md
├── VIVA.md
└── README.md
```

## Installation & Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=<your_api_key>
   ```

## Running the Project

- **Interactive CLI:**
  ```bash
  python main.py
  ```
- **Automated Assessment Tests:**
  ```bash
  python test_assessment.py
  ```

## Required `answer()` Function

`rag.py` exposes `answer(question: str) -> dict`, returning:
- Supported answer: `{"answer": "...", "sources": ["Page X", ...]}`
- Unsupported answer: `{"answer": "[not found]", "sources": []}`

## Assessment Questions

| Question | Expected Answer (Verified from PDF) | Sources |
|---|---|---|
| Q1 (72% attendance) | 4 marks; strictly DEBARRED from Final Exam (below 75% threshold) | `Page 7` |
| Q2 (Medical leave) | Within 7 days of recovery; late requests NOT accepted | `Page 24` |
| Q3 (Swimming pool/squash fee) | `[not found]` | `[]` |
| Q4 (New student club) | At least 40% batch support; Faculty Coordinator reviews first | `Page 38` |
| Q5 (Wi-Fi WPA2 password) | `[not found]` | `[]` |
