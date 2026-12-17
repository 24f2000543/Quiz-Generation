"""Standalone A2A (Agent-to-Agent) Specialist Service: Accuracy Reviewer.

Exposes:
- GET /.well-known/agent.json : Standard A2A Agent Card for discovery
- POST /a2a                   : JSON-RPC 2.0 A2A endpoint ("tasks/send")

The Accuracy Reviewer audits study notes and quiz questions against RAG chunks,
identifies unsupported questions, and revises them to be fully source-grounded.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from agents import call_llm_json
from rag import SimpleRAGIndex, TextChunk, compute_grounding_overlap

SUPPORT_THRESHOLD = 0.35


class AccuracyReviewerAgent:
    """Specialist agent that verifies RAG grounding and revises unsupported items."""

    name = "Accuracy Reviewer"

    def review(
        self,
        study_notes: dict[str, Any],
        draft_quiz: dict[str, Any],
        rag_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Audit notes and quiz questions; flag and revise unsupported questions."""
        chunks = [
            TextChunk(
                chunk_id=c["chunk_id"],
                text=c["text"],
                source_name=c.get("source_name", "course_material"),
                chunk_index=i,
            )
            for i, c in enumerate(rag_chunks)
        ]
        rag_index = SimpleRAGIndex(chunks)
        chunk_map = rag_index.get_chunk_map()

        # 1. Verify study note bullets
        notes_audit = []
        for sec in study_notes.get("sections", []):
            for bullet in sec.get("bullet_points", []):
                cid = bullet.get("citation_chunk_id", "")
                chunk_text = chunk_map.get(cid, {}).get("text", "")
                score = (
                    compute_grounding_overlap(bullet.get("point", ""), [chunk_text])
                    if chunk_text
                    else 0.0
                )
                notes_audit.append(
                    {
                        "heading": sec.get("heading", ""),
                        "point": bullet.get("point", ""),
                        "citation_chunk_id": cid,
                        "grounding_score": score,
                        "status": "SUPPORTED" if score >= SUPPORT_THRESHOLD else "LOW_SUPPORT",
                    }
                )

        # 2. Audit every draft quiz question and revise unsupported ones
        draft_questions = draft_quiz.get("questions", [])
        reviewed_questions: list[dict[str, Any]] = []
        revision_log: list[dict[str, Any]] = []
        unsupported_count = 0

        for idx, q in enumerate(draft_questions):
            qid = q.get("id", f"Q{idx + 1}")
            q_text = q.get("question", "")
            ans_key = q.get("correct_answer", "A")
            ans_text = q.get("options", {}).get(ans_key, "")
            cited_id = q.get("citation_chunk_id", "")

            # Check overlap against cited chunk and top RAG matches
            cited_text = chunk_map.get(cited_id, {}).get("text", "")
            rag_hits = rag_index.retrieve(f"{q_text} {ans_text}", top_k=2)
            candidate_texts = [t for t in [cited_text] + [h["text"] for h in rag_hits] if t]

            ans_score = compute_grounding_overlap(ans_text, candidate_texts)
            q_score = compute_grounding_overlap(q_text, candidate_texts)
            combined_score = round((0.65 * ans_score) + (0.35 * q_score), 4)

            llm_verdict = self._llm_check_question(q, candidate_texts)
            deterministic_support = (
                bool(cited_text)
                and ans_score >= SUPPORT_THRESHOLD
                and combined_score >= SUPPORT_THRESHOLD
            )
            # An LLM may add a rejection signal, but it cannot override missing
            # source evidence or the deterministic grounding checks.
            is_supported = deterministic_support and (
                llm_verdict is None or llm_verdict.get("supported") is True
            )

            if is_supported:
                best_chunk_id = cited_id if cited_text else (rag_hits[0]["chunk_id"] if rag_hits else "")
                reviewed_item = dict(q)
                reviewed_item["review_status"] = "SUPPORTED"
                reviewed_item["grounding_score"] = combined_score
                reviewed_item["citation_chunk_id"] = best_chunk_id
                reviewed_questions.append(reviewed_item)
            else:
                unsupported_count += 1
                reason = (
                    llm_verdict["reason"]
                    if llm_verdict
                    else (
                        f"Answer and question lack grounding in uploaded course chunks "
                        f"(answer overlap={ans_score}, combined={combined_score} < {SUPPORT_THRESHOLD})."
                    )
                )
                revised_item = self._revise_question(
                    qid=qid,
                    original_q=q,
                    rag_index=rag_index,
                    chunks=chunks,
                    fallback_index=idx,
                    llm_revision=llm_verdict.get("revised_question") if llm_verdict else None,
                )
                reviewed_questions.append(revised_item)
                revision_log.append(
                    {
                        "question_id": qid,
                        "status": "UNSUPPORTED_REVISED",
                        "original_question": q_text,
                        "original_answer": ans_text,
                        "issue": reason,
                        "revised_question": revised_item["question"],
                        "revised_answer": revised_item["options"][revised_item["correct_answer"]],
                        "citation_chunk_id": revised_item["citation_chunk_id"],
                        "new_grounding_score": revised_item["grounding_score"],
                    }
                )

        return {
            "reviewer_agent": self.name,
            "total_questions": len(draft_questions),
            "unsupported_found": unsupported_count,
            "revised_count": len(revision_log),
            "notes_audit_summary": {
                "checked": len(notes_audit),
                "supported": sum(1 for n in notes_audit if n["status"] == "SUPPORTED"),
            },
            "notes_audit": notes_audit,
            "revision_log": revision_log,
            "reviewed_quiz": {"questions": reviewed_questions},
        }

    def _llm_check_question(
        self, question_obj: dict[str, Any], evidence_texts: list[str]
    ) -> dict[str, Any] | None:
        """Optionally verify and revise a question using the configured LLM."""
        result = call_llm_json(
            system_prompt=(
                "You are the Accuracy Reviewer agent. Check whether the quiz question AND its "
                "correct answer are strictly supported by the provided RAG evidence chunks. "
                "Return JSON: {supported: bool, reason: str, revised_question: null or "
                "{id, question, options: {A,B,C,D}, correct_answer, explanation, citation_chunk_id}}."
            ),
            user_prompt=json.dumps(
                {"question": question_obj, "evidence_chunks": evidence_texts},
                indent=2,
            ),
        )
        if result and isinstance(result.get("supported"), bool):
            return result
        return None

    def _revise_question(
        self,
        qid: str,
        original_q: dict[str, Any],
        rag_index: SimpleRAGIndex,
        chunks: list[TextChunk],
        fallback_index: int,
        llm_revision: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Rewrite an unsupported question so it is strictly grounded in RAG chunks."""
        # Never trust an LLM revision merely because it returned valid-looking JSON.
        # Require a real source citation, four options, a valid answer key, and a
        # grounding score that passes the same threshold used by this reviewer.
        if isinstance(llm_revision, dict):
            revised = dict(llm_revision)
            options = revised.get("options")
            answer_key = revised.get("correct_answer")
            cid = revised.get("citation_chunk_id", "")
            chunk_text = rag_index.get_chunk_map().get(cid, {}).get("text", "")
            valid_shape = (
                isinstance(revised.get("question"), str) and bool(revised["question"].strip())
                and isinstance(options, dict) and all(k in options and isinstance(options[k], str) for k in ("A", "B", "C", "D"))
                and answer_key in ("A", "B", "C", "D")
                and bool(chunk_text)
            )
            score = compute_grounding_overlap(options.get(answer_key, ""), [chunk_text]) if valid_shape else 0.0
            if valid_shape and score >= SUPPORT_THRESHOLD:
                revised.update({
                    "id": qid, "citation_chunk_id": cid, "review_status": "REVISED",
                    "grounding_score": score, "revised_from": original_q.get("question", ""),
                })
                return revised

        if not chunks:
            return {
                "id": qid,
                "question": "No course chunks were available to verify this question.",
                "options": {"A": "N/A", "B": "N/A", "C": "N/A", "D": "N/A"},
                "correct_answer": "A",
                "explanation": "Source material empty.",
                "citation_chunk_id": "",
                "review_status": "REVISED",
                "grounding_score": 0.0,
                "revised_from": original_q.get("question", ""),
            }

        target_chunk = chunks[fallback_index % len(chunks)]
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", target_chunk.text)
            if len(s.strip()) > 20
        ]
        grounded_fact = sentences[-1] if sentences else target_chunk.text
        short_fact = (
            grounded_fact if len(grounded_fact) <= 150 else grounded_fact[:147].rstrip() + "..."
        )
        score = compute_grounding_overlap(short_fact, [target_chunk.text])

        return {
            "id": qid,
            "question": (
                f"Based strictly on {target_chunk.chunk_id} of the uploaded material, "
                "which statement is directly supported by the text?"
            ),
            "options": {
                "A": short_fact,
                "B": "The material states no retrieval or evidence is required.",
                "C": "The material recommends bypassing human teacher verification.",
                "D": "The material claims models never make mistakes on unseen notes.",
            },
            "correct_answer": "A",
            "explanation": f"Revised by Accuracy Reviewer using {target_chunk.chunk_id}: {short_fact}",
            "citation_chunk_id": target_chunk.chunk_id,
            "review_status": "REVISED",
            "grounding_score": score,
            "revised_from": original_q.get("question", ""),
        }


# --- FastAPI A2A Server ---

app = FastAPI(
    title="Accuracy Reviewer A2A Agent",
    description="A2A-compatible specialist agent that verifies RAG grounding and revises unsupported quiz questions.",
    version="1.0.0",
)

reviewer = AccuracyReviewerAgent()


class A2ARequest(BaseModel):
    jsonrpc: str = "2.0"
    id: str | None = None
    method: str
    params: dict[str, Any]


@app.get("/.well-known/agent.json")
def get_agent_card() -> dict[str, Any]:
    """Return the standard A2A Agent Card describing capabilities & skills."""
    base_url = os.getenv("A2A_REVIEWER_URL", "http://127.0.0.1:8001")
    return {
        "name": "Accuracy Reviewer Agent",
        "description": (
            "Audits study notes and draft quizzes against RAG chunks, detects "
            "unsupported questions, and revises them with verified citations."
        ),
        "url": f"{base_url}/a2a",
        "version": "1.0.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "verify_and_revise_quiz",
                "name": "Verify & Revise Study Quiz",
                "description": (
                    "Checks notes and draft questions against RAG chunks, identifies "
                    "unsupported questions, and returns revised, grounded questions."
                ),
                "tags": ["rag", "fact-checking", "quiz-review", "education"],
            }
        ],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "agent": "Accuracy Reviewer"}


@app.post("/a2a")
def handle_a2a_task(req: A2ARequest) -> dict[str, Any]:
    """Handle JSON-RPC 2.0 A2A tasks ('tasks/send' or 'message/send')."""
    if req.method not in {"tasks/send", "message/send"}:
        return {
            "jsonrpc": "2.0",
            "id": req.id,
            "error": {
                "code": -32601,
                "message": f"Unsupported A2A method '{req.method}'. Use 'tasks/send'.",
            },
        }

    task_id = req.params.get("id") or str(uuid.uuid4())
    message = req.params.get("message", {})
    parts = message.get("parts", [])

    payload: dict[str, Any] = {}
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "data":
            payload = part.get("data", {})
            break
        if isinstance(part, dict) and part.get("type") == "text":
            try:
                payload = json.loads(part.get("text", "{}"))
                break
            except json.JSONDecodeError:
                pass

    review_result = reviewer.review(
        study_notes=payload.get("study_notes", {}),
        draft_quiz=payload.get("draft_quiz", {}),
        rag_chunks=payload.get("rag_chunks", []),
    )

    return {
        "jsonrpc": "2.0",
        "id": req.id,
        "result": {
            "id": task_id,
            "status": {"state": "completed"},
            "artifacts": [
                {
                    "name": "accuracy_review_report",
                    "parts": [
                        {
                            "type": "data",
                            "data": review_result,
                        }
                    ],
                }
            ],
        },
    }


if __name__ == "__main__":
    uvicorn.run("a2a_reviewer:app", host="127.0.0.1", port=8001, reload=False)
