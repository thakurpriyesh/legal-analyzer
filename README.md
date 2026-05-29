# Lex — AI Legal Document Analyzer

> Instantly analyze contracts and legal documents with NLP. Detect clauses, score risk, extract entities, and get a plain-English briefing — all running locally.

---

## Project Structure

```
legal-analyzer/
├── backend/
│   ├── main.py            ← FastAPI app (NLP logic, API routes)
│   └── requirements.txt   ← Python dependencies
└── frontend/
    └── index.html         ← Single-file UI (no build step needed)
```

---

## How to Run

### 1. Create & activate a virtual environment

```bash
cd backend
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> The spaCy model (`en_core_web_sm`) is ~12 MB and only downloads once.

### 3. Start the backend server

```bash
uvicorn main:app --reload
```

The server starts at **http://localhost:8000**

FastAPI automatically serves the `frontend/` folder at the same address, so just open **http://localhost:8000** in your browser — no separate frontend server needed.

---

## What It Does

| Feature | Detail |
|---|---|
| **Clause Detection** | Identifies 10+ clause types — Termination, NDA, Liability, IP, Non-Compete, Force Majeure, and more |
| **Risk Assessment** | Scores High / Medium / Low risk with flagged terms per tier |
| **Entity Extraction** | Detects people, organizations, and locations via spaCy NER |
| **Key Info** | Pulls out dates, monetary amounts, and durations using regex |
| **Document Stats** | Word count, sentence count, estimated reading time |
| **Plain-English Summary** | Auto-generated executive briefing of findings |

---

## Input Methods

- **Upload PDF** — drag & drop or click to browse (text-based PDFs only; scanned/image PDFs are not supported)
- **Paste Text** — paste contract text directly into the editor

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python · FastAPI · uvicorn |
| NLP | spaCy `en_core_web_sm` · regex |
| PDF parsing | pdfplumber |
| Frontend | HTML · Vanilla CSS · JavaScript |
| Fonts | DM Serif Display · Inter · JetBrains Mono |

---

## Notes

- Runs entirely locally — no database, no login, no external API calls
- Scanned / image-only PDFs are not supported (no OCR)
- Tested on Python 3.10+
