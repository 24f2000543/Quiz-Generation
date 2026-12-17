# Viva Preparation Study Guide: Study Material & Quiz Generator

Use this guide to understand and confidently explain every part of the project during your viva.

---

## 1. 30-Second Elevator Pitch
> "I built a **Study Material and Quiz Generator** using a multi-agent RAG architecture. When course material is uploaded—either directly or triggered via an **n8n webhook**—a **Content Analyst** agent generates cited study notes and a **Quiz Creator** agent drafts MCQs using **TF-IDF RAG retrieval**. Next, the orchestrator calls an independent **Accuracy Reviewer** specialist over the **A2A (Agent-to-Agent) protocol** (`/.well-known/agent.json` + JSON-RPC `/a2a`), which flags unsupported questions and revises them to match the source text. Finally, a **Teacher Approval Gate** (Human-in-the-Loop) blocks finalization until a teacher explicitly approves the draft, after which **n8n** and local storage save the finalized JSON and Markdown outputs."

---

## 2. System Architecture Diagram

```text
  [Course Material: PDF / TXT / MD]
                 │
                 ▼  (Triggered by UI or n8n Webhook)
  ┌──────────────────────────────────────────────────────┐
  │           Main Orchestrator (main_api.py :8000)      │
  │                                                      │
  │  1. RAG Indexing (rag.py)                            │
  │     Extract text -> Overlapping chunks -> TF-IDF     │
  │                                                      │
  │  2. Content Analyst Agent (agents.py)                │
  │     Retrieves chunks -> Builds cited study notes     │
  │                                                      │
  │  3. Quiz Creator Agent (agents.py)                   │
  │     Drafts MCQs grounded in notes & RAG chunks       │
  └──────────────────────────┬───────────────────────────┘
                             │  A2A Protocol (HTTP JSON-RPC)
                             │  GET /.well-known/agent.json
                             │  POST /a2a (tasks/send)
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │       A2A Accuracy Reviewer (a2a_reviewer.py :8001)  │
  │  - Audits notes & quiz against RAG chunks            │
  │  - Flags UNSUPPORTED questions (score < 0.35)        │
  │  - Revises unsupported items with valid citations    │
  └──────────────────────────┬───────────────────────────┘
                             │
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │     Teacher Approval Gate (PENDING_TEACHER_APPROVAL) │
  │  - Finalization returns HTTP 403 until approved      │
  │  - Teacher reviews notes, revision log & quiz in UI  │
  └──────────────────────────┬───────────────────────────┘
                             │  Teacher clicks "Approve"
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │       Finalization & Storage (n8n + Local Files)     │
  │  - Status becomes APPROVED_FINALIZED                 │
  │  - Saves JSON & Markdown in approved_outputs/        │
  │  - Sends approved payload to n8n storage webhook     │
  └──────────────────────────────────────────────────────┘
```

---

## 3. File-by-File Map (What Each File Does)

| File | Responsibility | Key Viva Point |
| :--- | :--- | :--- |
| `rag.py` | PDF/TXT extraction, overlapping chunking, TF-IDF cosine similarity, grounding overlap score. | Runs 100% locally with `pypdf` and `numpy`; zero external vector DB setup needed. |
| `agents.py` | `ContentAnalystAgent` and `QuizCreatorAgent`. | Supports OpenAI LLM via `.env`, plus deterministic local extractive fallback. |
| `a2a_reviewer.py` | Remote A2A server (`:8001`) hosting `AccuracyReviewerAgent`. | Implements A2A Agent Card (`/.well-known/agent.json`) and JSON-RPC `tasks/send`. |
| `main_api.py` | FastAPI Orchestrator (`:8000`), job state machine, Teacher Approval Gate (`403` if unapproved), n8n hooks. | Enforces `PENDING_TEACHER_APPROVAL` -> `APPROVED_FINALIZED`. |
| `n8n_workflow.json` | Importable n8n workflow with initiation webhook, approval check (`If` node), and file storage. | Handles automation boundary: initiate generation + store approved output. |
| `app_ui.py` | Streamlit frontend (`:8501`) for upload, citation inspection, revision diff, and teacher sign-off. | Shows original unsupported question vs. revised question side by side. |
| `run_all.py` | Starts `:8001`, `:8000`, and `:8501` in one command. | Simplifies live demo during viva. |
| `test_pipeline.py` | Automated `pytest` suite covering RAG, A2A, revision, 403 gate, and storage. | Proves every requirement works deterministically. |

---

## 4. Deep-Dive Concepts for Viva Questions

### A. How RAG Works in This Project (`rag.py`)
1. **Ingestion**: `extract_text_from_bytes()` reads `.txt`/`.md` directly or extracts pages from `.pdf` using `pypdf.PdfReader`.
2. **Chunking**: `chunk_text()` splits text into overlapping chunks (~120 words per chunk, 25-word overlap) labeled `chunk_1`, `chunk_2`, etc. Overlap prevents sentences/ideas from getting cut off at boundaries.
3. **Indexing & Retrieval**: `SimpleRAGIndex` removes stopwords, builds a TF-IDF (Term Frequency–Inverse Document Frequency) matrix normalized to unit length, and computes **cosine similarity** via dot product (`self.matrix @ q_vec`) to return the `top_k` relevant chunks.
4. **Citations**: Every bullet point in Study Notes and every Quiz Question records a `citation_chunk_id` so the teacher can verify the exact source paragraph.

### B. Multi-Agent Roles (`agents.py` & `a2a_reviewer.py`)
1. **Content Analyst**: Summarizes the document, groups key points under headings, and extracts `Term -> Definition` pairs, citing `chunk_id`s.
2. **Quiz Creator**: Generates multiple-choice questions (`A, B, C, D`), correct answer key, and explanation grounded in the notes and RAG chunks. (Includes an optional demo toggle to insert 1 ungrounded draft question so the reviewer's revision capability is immediately visible.)
3. **Accuracy Reviewer (A2A Specialist)**: Audits both notes and quiz items against the RAG chunks. It computes a weighted grounding overlap score (`0.65 * answer_overlap + 0.35 * question_overlap`). Any item scoring below `0.35` (or flagged by the LLM) is marked **UNSUPPORTED**, logged in `revision_log`, and **rewritten** using verified content from a real chunk.

### C. Why and How A2A (Agent-to-Agent Protocol) is Used
- **What is A2A?** An open protocol allowing autonomous agents running on separate services/ports to discover each other and delegate tasks using standard HTTP + JSON-RPC 2.0.
- **Discovery**: The orchestrator fetches `GET http://127.0.0.1:8001/.well-known/agent.json` (the **Agent Card**) to inspect the specialist's name, endpoint URL, and `verify_and_revise_quiz` skill.
- **Execution**: The orchestrator sends a JSON-RPC 2.0 `tasks/send` request to `POST /a2a` containing the draft notes, draft quiz, and RAG chunks. The Accuracy Reviewer returns a completed task object containing the `accuracy_review_report` artifact.

### D. How Unsupported Questions Are Detected & Revised
1. For each draft question, `AccuracyReviewerAgent` extracts the question text and the correct answer text.
2. It retrieves the cited chunk + top-2 matching RAG chunks and measures **lexical grounding overlap** (and LLM verification if an API key is provided).
3. If the question/answer relies on outside or fabricated claims (e.g., *"requires a 500 THz orbital quantum cluster"*), the grounding score falls below `0.35`.
4. `_revise_question()` replaces the unsupported question with a new question built strictly from an actual course chunk, attaches the true `citation_chunk_id`, recomputes the grounding score, sets `review_status = "REVISED"`, and records both the old and new versions in `revision_log`.

### E. n8n Integration & Teacher Approval Gate
- **Why Teacher Approval?** In education, AI hallucinations can mislead students. A **Human-in-the-Loop (HITL)** gate ensures accountability: generated outputs enter `PENDING_TEACHER_APPROVAL`. Calling `/api/jobs/{id}/finalize` before approval returns **HTTP 403 Forbidden**.
- **How n8n Fits In**:
  - **Initiation**: n8n's `1. Webhook - Initiate Generation` receives course text and calls `POST /api/generate-text` on the orchestrator.
  - **Storage**: Once the teacher approves in the UI (`POST /api/jobs/{id}/approve`), the orchestrator transitions status to `APPROVED_FINALIZED`, saves `.json` + `.md` in `approved_outputs/`, and forwards the approved payload to n8n's `4. Webhook - Store Approved Output`, where n8n double-checks `status == "APPROVED_FINALIZED"` in an `If` node before writing to storage.

---

## 5. Top 15 Expected Viva Questions & Crisp Answers

1. **Q: Why did you separate the Accuracy Reviewer into its own server?**
   *A:* To demonstrate the **A2A (Agent-to-Agent) protocol** cleanly. Running the Accuracy Reviewer on port `8001` with its own Agent Card (`/.well-known/agent.json`) lets the orchestrator discover and invoke it as an independent specialist service over HTTP JSON-RPC.

2. **Q: What is the difference between RAG and fine-tuning, and why use RAG here?**
   *A:* Fine-tuning bakes knowledge into model weights (expensive and static). **RAG** retrieves relevant passages at runtime from whatever course PDF/notes the teacher uploads, keeping notes and quiz answers up-to-date, citable, and easy to audit.

3. **Q: How does your TF-IDF retriever work without an external vector database?**
   *A:* `SimpleRAGIndex` tokenizes chunks, weights terms by TF-IDF (giving higher importance to rare domain words), normalizes vectors, and ranks chunks by cosine similarity (`matrix @ query_vector`) using `numpy`.

4. **Q: Why do you use overlapping chunks in `chunk_text()`?**
   *A:* A 25-word overlap prevents important sentences or definitions from being split across chunk boundaries and losing context during retrieval.

5. **Q: How does the Accuracy Reviewer decide if a question is unsupported?**
   *A:* It checks the question and its correct answer against the cited chunk and top RAG matches. If the weighted grounding overlap score is `< 0.35` (or the optional LLM verifier marks it unsupported), it flags the question as `UNSUPPORTED` and revises it.

6. **Q: What happens to an unsupported question after it is flagged?**
   *A:* It is not silently dropped—it is **revised** using verified text from an indexed chunk, assigned a `REVISED` status with its new `citation_chunk_id` and `grounding_score`, and logged in `revision_log` so the teacher can compare before vs. after.

7. **Q: What is inside an A2A Agent Card?**
   *A:* Metadata in JSON at `/.well-known/agent.json` describing the agent's `name`, `description`, service `url`, `capabilities`, input/output modes, and `skills` (such as `verify_and_revise_quiz`).

8. **Q: How do you enforce Teacher Approval before finalization?**
   *A:* Every newly generated job starts in `PENDING_TEACHER_APPROVAL`. Both the `/api/jobs/{id}/finalize` endpoint (returns `403 Forbidden`) and the n8n `If` node (`status == "APPROVED_FINALIZED"`) block storage until `/api/jobs/{id}/approve` is submitted with a teacher's name and `"approve"` decision.

9. **Q: What happens if a teacher rejects a draft?**
   *A:* Status becomes `REJECTED_BY_TEACHER`, nothing is written to `approved_outputs/`, and finalization remains blocked (`403`).

10. **Q: Can the teacher edit the generated output before approving?**
    *A:* Yes. In the Streamlit approval form, the teacher can edit the study notes summary and add review comments before clicking Approve & Store.

11. **Q: What role does n8n play in this architecture?**
    *A:* n8n handles workflow orchestration at the edges: (1) initiating the generation pipeline via a webhook trigger, and (2) verifying the `APPROVED_FINALIZED` flag and storing the approved output when the teacher signs off.

12. **Q: Does this project require an OpenAI API key to run?**
    *A:* No. If `OPENAI_API_KEY` is provided in `.env`, all three agents use the LLM; if absent, they automatically use a deterministic local extractive mode so the entire RAG + A2A + Teacher Approval + storage flow works offline.

13. **Q: How do you handle PDF files?**
    *A:* `extract_text_from_bytes()` in `rag.py` detects `.pdf` uploads and extracts text page-by-page using `pypdf.PdfReader`.

14. **Q: How did you verify the system works correctly?**
    *A:* With `pytest` in `test_pipeline.py`, testing TF-IDF retrieval, the A2A Agent Card and `tasks/send` revision behavior, the `403` pre-approval block, and file creation in `approved_outputs/` after approval.

15. **Q: What are the limitations and future improvements?**
    *A:* TF-IDF matches keywords rather than semantic synonyms; upgrading `SimpleRAGIndex` to dense sentence embeddings (e.g., `text-embedding-3-small` or `sentence-transformers` + FAISS) and adding multi-turn teacher chat revision would improve semantic recall.

---

## 6. 2-Minute Live Viva Demo Checklist

1. Start everything: `python run_all.py`
2. Open **http://localhost:8501** in your browser.
3. Click **"Initiate Generation via n8n"** using the built-in sample lecture notes.
4. Show **Study Notes** tab -> expand a `[chunk_id]` evidence box to show **RAG citations**.
5. Show **A2A Accuracy Review & Revisions** tab -> point out `A2A HTTP JSON-RPC`, the **original unsupported question** (`satellite quantum-GPU hardware`), and the **revised grounded question**.
6. Click **"Test Finalize Without Approval"** -> show the **HTTP 403 error** proving the Teacher Approval Gate works.
7. Enter Teacher Name and click **"Approve, Finalize & Store (via n8n)"** -> show `APPROVED_FINALIZED` and the saved `.json` / `.md` files in `approved_outputs/`.
8. *(Bonus)* Open **http://127.0.0.1:8001/.well-known/agent.json** to show the live A2A Agent Card, and show `n8n_workflow.json`!
