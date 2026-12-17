"""Main Orchestrator API for the Study Material & Quiz Generator.

Pipeline:
1. Receive uploaded course material (via UI or n8n initiate webhook).
2. Chunk & index material with SimpleRAGIndex (rag.py).
3. Run Content Analyst agent -> cited Study Notes.
4. Run Quiz Creator agent -> Draft Quiz.
5. Call Accuracy Reviewer specialist via A2A protocol (GET /.well-known/agent.json + POST /a2a)
   to audit grounding, identify unsupported questions, and revise them.
6. Pause at Teacher Approval Gate (PENDING_TEACHER_APPROVAL).
7. Upon teacher approval, finalize and store output (via n8n store webhook + approved_outputs/).
"""

from __future__ import annotations

import json
import os
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from a2a_reviewer import AccuracyReviewerAgent
from agents import ContentAnalystAgent, QuizCreatorAgent
from rag import SimpleRAGIndex, chunk_text, extract_text_from_bytes

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
JOBS_DIR = BASE_DIR / "jobs"
APPROVED_DIR = BASE_DIR / "approved_outputs"
JOBS_DIR.mkdir(exist_ok=True)
APPROVED_DIR.mkdir(exist_ok=True)

TEACHER_APPROVAL_TOKEN = os.getenv("TEACHER_APPROVAL_TOKEN", "demo-teacher-123").strip()
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
A2A_REVIEWER_URL = os.getenv("A2A_REVIEWER_URL", "http://127.0.0.1:8001").rstrip("/")
N8N_INITIATE_WEBHOOK_URL = os.getenv("N8N_INITIATE_WEBHOOK_URL", "").strip()
N8N_STORE_WEBHOOK_URL = os.getenv("N8N_STORE_WEBHOOK_URL", "").strip()

app = FastAPI(
    title="Study Material & Quiz Generator Orchestrator",
    description="Multi-agent RAG study notes and quiz assistant with A2A review, n8n orchestration, and Teacher Approval gate.",
    version="1.0.0",
)

content_analyst = ContentAnalystAgent()
quiz_creator = QuizCreatorAgent()
local_reviewer_fallback = AccuracyReviewerAgent()


class GenerateTextRequest(BaseModel):
    filename: str = "course_material.txt"
    content: str
    topic_focus: str = ""
    num_questions: int = 5
    simulate_unsupported_draft: bool = True
    triggered_by: str = "api_direct"

    def validate_request(self):
        if not self.content.strip():
            raise HTTPException(status_code=400, detail="Course material cannot be empty.")
        if len(self.content.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Course material exceeds the 10 MB limit.")
        if not 1 <= self.num_questions <= 15:
            raise HTTPException(status_code=422, detail="num_questions must be between 1 and 15.")


class TeacherDecisionRequest(BaseModel):
    teacher_name: str
    decision: str  # "approve" or "reject"
    teacher_notes: str = ""
    edited_summary: str | None = None
    teacher_token: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_job(job: dict[str, Any]) -> None:
    path = JOBS_DIR / f"{job['job_id']}.json"
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")


def _load_job(job_id: str) -> dict[str, Any]:
    path = JOBS_DIR / f"{job_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def _call_accuracy_reviewer_via_a2a(
    study_notes: dict[str, Any],
    draft_quiz: dict[str, Any],
    rag_chunks: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Discover and invoke the Accuracy Reviewer specialist over the A2A protocol."""
    card_url = f"{A2A_REVIEWER_URL}/.well-known/agent.json"
    a2a_url = f"{A2A_REVIEWER_URL}/a2a"

    rpc_payload = {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": "tasks/send",
        "params": {
            "id": str(uuid.uuid4()),
            "message": {
                "role": "user",
                "parts": [
                    {
                        "type": "data",
                        "data": {
                            "study_notes": study_notes,
                            "draft_quiz": draft_quiz,
                            "rag_chunks": rag_chunks,
                        },
                    }
                ],
            },
        },
    }

    try:
        is_local_a2a = "127.0.0.1" in A2A_REVIEWER_URL or "localhost" in A2A_REVIEWER_URL
        with httpx.Client(timeout=30.0, trust_env=not is_local_a2a) as client:
            card_resp = client.get(card_url)
            card_resp.raise_for_status()
            agent_card = card_resp.json()
            endpoint = agent_card.get("url") or a2a_url

            task_resp = client.post(endpoint, json=rpc_payload)
            task_resp.raise_for_status()
            task_json = task_resp.json()

        artifacts = task_json.get("result", {}).get("artifacts", [])
        review_data = artifacts[0]["parts"][0]["data"]
        meta = {
            "transport": "A2A HTTP JSON-RPC",
            "agent_card_url": card_url,
            "a2a_endpoint": endpoint,
            "agent_name": agent_card.get("name", "Accuracy Reviewer Agent"),
            "task_status": task_json.get("result", {}).get("status", {}).get("state"),
        }
        return review_data, meta
    except Exception as exc:
        # Clean fallback if standalone A2A server isn't started separately
        review_data = local_reviewer_fallback.review(study_notes, draft_quiz, rag_chunks)
        meta = {
            "transport": "in_process_fallback",
            "reason": f"Remote A2A server unreachable ({exc}); used local AccuracyReviewerAgent.",
            "agent_card_url": card_url,
            "a2a_endpoint": a2a_url,
        }
        return review_data, meta


def _run_generation_pipeline(
    filename: str,
    raw_text: str,
    topic_focus: str,
    num_questions: int,
    simulate_unsupported_draft: bool,
    triggered_by: str,
) -> dict[str, Any]:
    """Execute RAG indexing -> Content Analyst -> Quiz Creator -> A2A Reviewer."""
    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="Uploaded course material is empty.")

    chunks = chunk_text(raw_text, source_name=filename)
    rag_index = SimpleRAGIndex(chunks)
    chunk_dicts = [
        {"chunk_id": c.chunk_id, "source_name": c.source_name, "text": c.text}
        for c in chunks
    ]

    study_notes = content_analyst.analyze(rag_index, topic_focus=topic_focus)
    draft_quiz = quiz_creator.create_quiz(
        study_notes=study_notes,
        rag_index=rag_index,
        num_questions=max(1, min(15, num_questions)),
        simulate_unsupported_draft=simulate_unsupported_draft,
    )
    review_report, a2a_meta = _call_accuracy_reviewer_via_a2a(
        study_notes=study_notes,
        draft_quiz=draft_quiz,
        rag_chunks=chunk_dicts,
    )

    job_id = f"job_{uuid.uuid4().hex[:8]}"
    job = {
        "job_id": job_id,
        "created_at": _now_iso(),
        "triggered_by": triggered_by,
        "status": "PENDING_TEACHER_APPROVAL",
        "source_filename": filename,
        "topic_focus": topic_focus,
        "num_chunks": len(chunk_dicts),
        "rag_chunks": chunk_dicts,
        "study_notes": study_notes,
        "draft_quiz": draft_quiz,
        "accuracy_review": review_report,
        "final_quiz": review_report.get("reviewed_quiz", draft_quiz),
        "a2a_metadata": a2a_meta,
        "teacher_approval": None,
        "storage_result": None,
    }
    _save_job(job)
    return job


def _format_markdown_export(job: dict[str, Any]) -> str:
    """Format approved study notes and quiz into a clean Markdown study packet."""
    notes = job["study_notes"]
    quiz = job["final_quiz"]
    approval = job["teacher_approval"] or {}

    lines = [
        f"# {notes.get('title', 'Study Material')}",
        "",
        f"- **Job ID:** `{job['job_id']}`",
        f"- **Source Material:** `{job['source_filename']}`",
        f"- **Approved By:** {approval.get('teacher_name', 'Unknown')}",
        f"- **Approved At:** {approval.get('approved_at', '')}",
        "",
        "## Summary",
        notes.get("summary", ""),
        "",
        "## Study Notes (RAG-Grounded)",
    ]
    for sec in notes.get("sections", []):
        lines.append(f"### {sec.get('heading', 'Section')}")
        for b in sec.get("bullet_points", []):
            lines.append(f"- {b['point']} *(Source: `{b['citation_chunk_id']}`)*")
        lines.append("")

    if notes.get("key_terms"):
        lines.append("## Key Terms")
        for kt in notes["key_terms"]:
            lines.append(f"- **{kt['term']}**: {kt['definition']} *(`{kt['citation_chunk_id']}`)*")
        lines.append("")

    lines.append("## Approved Quiz")
    for q in quiz.get("questions", []):
        lines.append(f"### {q['id']}: {q['question']}")
        for opt_key, opt_val in q.get("options", {}).items():
            lines.append(f"- **{opt_key}.** {opt_val}")
        lines.append(f"- **Correct Answer:** {q.get('correct_answer')}")
        lines.append(f"- **Explanation:** {q.get('explanation')} *(`{q.get('citation_chunk_id')}`)*")
        lines.append("")

    return "\n".join(lines)


def _store_approved_output(job: dict[str, Any]) -> dict[str, Any]:
    """Save approved output locally and forward to n8n storage webhook if configured."""
    json_path = APPROVED_DIR / f"{job['job_id']}.json"
    md_path = APPROVED_DIR / f"{job['job_id']}.md"

    json_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown_export(job), encoding="utf-8")

    n8n_storage_status = "local_only (N8N_STORE_WEBHOOK_URL not set)"
    n8n_response_body: Any = None

    if N8N_STORE_WEBHOOK_URL:
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    N8N_STORE_WEBHOOK_URL,
                    json={
                        "job_id": job["job_id"],
                        "status": job["status"],
                        "source_filename": job["source_filename"],
                        "teacher_approval": job["teacher_approval"],
                        "study_notes": job["study_notes"],
                        "final_quiz": job["final_quiz"],
                    },
                )
                resp.raise_for_status()
                n8n_storage_status = f"sent_to_n8n_webhook ({resp.status_code})"
                n8n_response_body = resp.text[:500]
        except Exception as exc:
            n8n_storage_status = f"n8n_webhook_failed_saved_locally ({exc})"

    return {
        "stored_at": _now_iso(),
        "json_path": str(json_path),
        "markdown_path": str(md_path),
        "n8n_storage_status": n8n_storage_status,
        "n8n_response": n8n_response_body,
    }


# --- API Endpoints ---


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "Study Material & Quiz Orchestrator"}


@app.post("/api/generate")
async def generate_from_upload(
    file: UploadFile = File(...),
    topic_focus: str = Form(""),
    num_questions: int = Form(5),
    simulate_unsupported_draft: bool = Form(True),
    triggered_by: str = Form("ui_upload"),
) -> dict[str, Any]:
    """Upload PDF/TXT/MD course material and run the full generation pipeline."""
    filename = Path(file.filename or "course.txt").name
    if Path(filename).suffix.lower() not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=415, detail="Only PDF, TXT, and MD files are supported.")
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 10 MB limit.")
    raw_text = extract_text_from_bytes(filename, raw_bytes)
    return _run_generation_pipeline(
        filename=filename,
        raw_text=raw_text,
        topic_focus=topic_focus,
        num_questions=num_questions,
        simulate_unsupported_draft=simulate_unsupported_draft,
        triggered_by=triggered_by,
    )


@app.post("/api/generate-text")
def generate_from_text(req: GenerateTextRequest) -> dict[str, Any]:
    """JSON endpoint (ideal for n8n HTTP Request nodes) to trigger generation."""
    req.validate_request()
    return _run_generation_pipeline(
        filename=req.filename,
        raw_text=req.content,
        topic_focus=req.topic_focus,
        num_questions=req.num_questions,
        simulate_unsupported_draft=req.simulate_unsupported_draft,
        triggered_by=req.triggered_by,
    )


@app.post("/api/n8n/initiate")
def initiate_via_n8n(req: GenerateTextRequest) -> dict[str, Any]:
    """Initiate generation via n8n webhook if configured, else via local n8n-compatible flow."""
    req.validate_request()
    if N8N_INITIATE_WEBHOOK_URL:
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(N8N_INITIATE_WEBHOOK_URL, json=req.model_dump())
                resp.raise_for_status()
                return {
                    "initiated_via": "n8n_external_webhook",
                    "webhook_url": N8N_INITIATE_WEBHOOK_URL,
                    "result": resp.json(),
                }
        except Exception as exc:
            # Fall back to local trigger while reporting why external n8n failed
            job = _run_generation_pipeline(
                filename=req.filename,
                raw_text=req.content,
                topic_focus=req.topic_focus,
                num_questions=req.num_questions,
                simulate_unsupported_draft=req.simulate_unsupported_draft,
                triggered_by=f"n8n_fallback ({exc})",
            )
            return {"initiated_via": "n8n_local_fallback", "result": job}

    job = _run_generation_pipeline(
        filename=req.filename,
        raw_text=req.content,
        topic_focus=req.topic_focus,
        num_questions=req.num_questions,
        simulate_unsupported_draft=req.simulate_unsupported_draft,
        triggered_by="n8n_webhook_simulator",
    )
    return {"initiated_via": "n8n_webhook_simulator", "result": job}


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    """List all generated jobs with summary status."""
    jobs = []
    for path in sorted(JOBS_DIR.glob("*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        jobs.append(
            {
                "job_id": data["job_id"],
                "created_at": data["created_at"],
                "source_filename": data["source_filename"],
                "status": data["status"],
                "triggered_by": data.get("triggered_by"),
                "unsupported_found": data.get("accuracy_review", {}).get("unsupported_found", 0),
            }
        )
    return jobs


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    """Retrieve complete details for a generation job."""
    return _load_job(job_id)


@app.post("/api/jobs/{job_id}/approve")
def decide_job(job_id: str, req: TeacherDecisionRequest) -> dict[str, Any]:
    """Teacher Approval Gate: approve (and store) or reject a pending generation job."""
    if not TEACHER_APPROVAL_TOKEN or not secrets.compare_digest(req.teacher_token, TEACHER_APPROVAL_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid teacher approval passcode.")
    job = _load_job(job_id)
    if job.get("status") != "PENDING_TEACHER_APPROVAL":
        raise HTTPException(status_code=409, detail=f"Job is already {job.get('status')} and cannot be changed.")
    if not req.teacher_name.strip():
        raise HTTPException(status_code=400, detail="Teacher name is required.")

    decision = req.decision.strip().lower()
    if decision not in {"approve", "reject"}:
        raise HTTPException(status_code=400, detail="Decision must be 'approve' or 'reject'.")

    if req.edited_summary is not None and req.edited_summary.strip():
        job["study_notes"]["summary"] = req.edited_summary.strip()

    if decision == "reject":
        job["status"] = "REJECTED_BY_TEACHER"
        job["teacher_approval"] = {
            "approved": False,
            "teacher_name": req.teacher_name.strip(),
            "teacher_notes": req.teacher_notes.strip(),
            "decided_at": _now_iso(),
        }
        _save_job(job)
        return job

    job["status"] = "APPROVED_FINALIZED"
    job["teacher_approval"] = {
        "approved": True,
        "teacher_name": req.teacher_name.strip(),
        "teacher_notes": req.teacher_notes.strip(),
        "approved_at": _now_iso(),
    }
    job["storage_result"] = _store_approved_output(job)
    _save_job(job)
    return job


@app.post("/api/jobs/{job_id}/finalize")
def finalize_job(job_id: str) -> dict[str, Any]:
    """Enforce Teacher Approval before finalization/storage."""
    job = _load_job(job_id)
    if job["status"] != "APPROVED_FINALIZED":
        raise HTTPException(
            status_code=403,
            detail=(
                f"Cannot finalize job '{job_id}' while status is '{job['status']}'. "
                "Teacher approval is strictly required before finalization."
            ),
        )
    if not job.get("storage_result"):
        job["storage_result"] = _store_approved_output(job)
        _save_job(job)
    return {"status": "finalized", "storage_result": job["storage_result"]}


if __name__ == "__main__":
    uvicorn.run("main_api:app", host="127.0.0.1", port=8000, reload=False)
