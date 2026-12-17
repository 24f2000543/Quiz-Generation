# Study Material & Quiz Generator

A simple, modular Multi-Agent RAG assistant that generates **RAG-grounded study notes and quizzes** from uploaded course material (`.txt`, `.md`, `.pdf`), validates and revises unsupported quiz questions via an **A2A Accuracy Reviewer**, supports **n8n** workflow webhooks, and enforces a **Teacher Approval Gate** before final storage.

## Architecture Overview

1. **RAG Module (`rag.py`)**: Extracts text from TXT/MD/PDF, splits into overlapping chunks (`chunk_1`, `chunk_2`, ...), and retrieves top-k passages using TF-IDF + Cosine Similarity.
2. **Content Analyst Agent (`agents.py`)**: Synthesizes structured study notes and key terms with explicit `[chunk_id]` citations.
3. **Quiz Creator Agent (`agents.py`)**: Drafts multiple-choice questions grounded in the study notes and RAG chunks.
4. **Accuracy Reviewer via A2A (`a2a_reviewer.py`)**: Runs as an independent A2A service (`GET /.well-known/agent.json`, `POST /a2a`), checks every note and quiz question against RAG chunks, **identifies unsupported questions**, and **revises them** with verified citations.
5. **Orchestrator & Teacher Approval Gate (`main_api.py`)**: Pauses every generated job at `PENDING_TEACHER_APPROVAL`, blocks finalization (`HTTP 403`) until a teacher approves, and stores approved outputs in `approved_outputs/` (and via n8n webhook if configured).
6. **n8n Workflow (`n8n_workflow.json`)**: Ready-to-import workflow that initiates generation via webhook and stores teacher-approved outputs.
7. **Streamlit UI (`app_ui.py`)**: Clean web interface for uploading files, inspecting RAG citations & A2A revisions, and performing Teacher Approval.

## Quick Start

### 1. Run Everything with One Command
```powershell
python run_all.py
```
- **Streamlit UI:** http://localhost:8501
- **Orchestrator API (Swagger):** http://127.0.0.1:8000/docs
- **A2A Agent Card:** http://127.0.0.1:8001/.well-known/agent.json

> **Teacher approval security:** The demo passcode defaults to `demo-teacher-123` when no environment variable is set. Set a unique `TEACHER_APPROVAL_TOKEN` in `.env` before sharing or deploying the app. This is a simple shared-passcode gate, not a full user-account system.

> **No API key required!** By default, the system runs in **Local Extractive Mode** so everything works offline. To use an LLM (OpenAI / compatible), copy `.env.example` to `.env` and add `OPENAI_API_KEY`.

### 2. Optional: Connect Real n8n
1. Start n8n (e.g., `npx n8n` or n8n Cloud).
2. Import `n8n_workflow.json` into n8n and activate it.
3. Set `N8N_INITIATE_WEBHOOK_URL` and `N8N_STORE_WEBHOOK_URL` in `.env`.

### 3. Run Automated Tests
```powershell
pytest -v
```
