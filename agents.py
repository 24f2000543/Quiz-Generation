"""Specialist Agents: Content Analyst and Quiz Creator.

Uses an OpenAI-compatible LLM when OPENAI_API_KEY is configured, and falls back
cleanly to deterministic local extractive generation when no API key is present.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv

from rag import SimpleRAGIndex

load_dotenv()


def _get_openai_client():
    """Return an OpenAI client if OPENAI_API_KEY is set, else None."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI

        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        return OpenAI(api_key=api_key, base_url=base_url)
    except Exception:
        return None


def call_llm_json(system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
    """Call configured LLM expecting JSON output; return None if unavailable."""
    client = _get_openai_client()
    if client is None:
        return None
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        return json.loads(raw)
    except Exception:
        return None


def _split_sentences(text: str) -> list[str]:
    """Split text into clean, readable sentences."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 20]


def _extract_heading(chunk_text: str, default_index: int) -> str:
    """Extract markdown/numeric heading if present, else synthesize a concise title."""
    match = re.match(r"^(?:#{1,3}\s*|\d+\.\s*)([^\n:?.!]{4,70})", chunk_text.strip())
    if match:
        return match.group(1).strip()
    words = chunk_text.split()[:7]
    return " ".join(words).rstrip(".,;:") + f" (Topic {default_index})"


class ContentAnalystAgent:
    """Analyzes course material using RAG chunks to build cited study notes."""

    name = "Content Analyst"

    def analyze(self, rag_index: SimpleRAGIndex, topic_focus: str = "") -> dict[str, Any]:
        """Generate structured, RAG-grounded study notes from indexed chunks."""
        query = topic_focus.strip() or "key concepts definitions steps architecture summary"
        retrieved = rag_index.retrieve(query, top_k=min(6, len(rag_index.chunks)))
        # Ensure we cover the full document sequentially if few chunks exist.
        all_chunks = [
            {
                "chunk_id": c.chunk_id,
                "source_name": c.source_name,
                "text": c.text,
                "score": 1.0,
            }
            for c in rag_index.chunks
        ]
        context_chunks = retrieved if len(all_chunks) > 6 else all_chunks

        llm_result = call_llm_json(
            system_prompt=(
                "You are the Content Analyst agent. Create clear, concise study notes "
                "STRICTLY from the provided course chunks. Every bullet point and key term "
                "must cite its exact chunk_id. Return JSON with keys: "
                "title (str), summary (str), sections (list of {heading, bullet_points: "
                "list of {point, citation_chunk_id, evidence}}), and key_terms "
                "(list of {term, definition, citation_chunk_id})."
            ),
            user_prompt=json.dumps(
                {"topic_focus": topic_focus, "retrieved_chunks": context_chunks},
                indent=2,
            ),
        )
        if llm_result and "sections" in llm_result:
            llm_result["mode"] = "llm"
            llm_result["rag_chunks_used"] = [c["chunk_id"] for c in context_chunks]
            return llm_result

        return self._local_analyze(context_chunks, topic_focus)

    def _local_analyze(
        self, chunks: list[dict[str, Any]], topic_focus: str
    ) -> dict[str, Any]:
        """Deterministic extractive study-note builder grounded in RAG chunks."""
        if not chunks:
            return {
                "title": "Empty Study Notes",
                "summary": "No readable text was found in the uploaded material.",
                "sections": [],
                "key_terms": [],
                "mode": "local_extractive",
                "rag_chunks_used": [],
            }

        first_line = chunks[0]["text"].split(".")[0]
        title = _extract_heading(first_line, 1)
        if topic_focus.strip():
            title = f"{title} — Focus: {topic_focus.strip()}"

        sections = []
        key_terms = []
        summary_sentences = []

        for idx, chunk in enumerate(chunks, start=1):
            sentences = _split_sentences(chunk["text"])
            if not sentences:
                sentences = [chunk["text"]]
            summary_sentences.append(sentences[0])

            bullet_points = []
            for sent in sentences[:3]:
                bullet_points.append(
                    {
                        "point": sent,
                        "citation_chunk_id": chunk["chunk_id"],
                        "evidence": sent,
                    }
                )

            sections.append(
                {
                    "heading": _extract_heading(chunk["text"], idx),
                    "bullet_points": bullet_points,
                }
            )

            # Extract simple "X is Y" definitions for the glossary.
            for sent in sentences:
                def_match = re.match(
                    r"^([A-Z][A-Za-z0-9\s\-()]{2,45}?)\s+(?:is|are|refers to|means)\s+(.+)$",
                    sent.lstrip("#0123456789. "),
                )
                if def_match and len(key_terms) < 6:
                    key_terms.append(
                        {
                            "term": def_match.group(1).strip(),
                            "definition": sent.lstrip("#0123456789. "),
                            "citation_chunk_id": chunk["chunk_id"],
                        }
                    )

        return {
            "title": title,
            "summary": " ".join(summary_sentences[:2]),
            "sections": sections,
            "key_terms": key_terms,
            "mode": "local_extractive",
            "rag_chunks_used": [c["chunk_id"] for c in chunks],
        }


class QuizCreatorAgent:
    """Drafts multiple-choice quiz questions grounded in RAG chunks and notes."""

    name = "Quiz Creator"

    def create_quiz(
        self,
        study_notes: dict[str, Any],
        rag_index: SimpleRAGIndex,
        num_questions: int = 5,
        simulate_unsupported_draft: bool = True,
    ) -> dict[str, Any]:
        """Generate a draft quiz; optionally include one unsupported item for review."""
        chunks = [
            {"chunk_id": c.chunk_id, "text": c.text} for c in rag_index.chunks
        ]

        llm_result = call_llm_json(
            system_prompt=(
                "You are the Quiz Creator agent. Create multiple-choice questions based on "
                "the study notes and RAG chunks. Return JSON with key 'questions', a list of "
                f"{num_questions} objects each having: id (str like Q1), question (str), "
                "options (dict with keys A, B, C, D), correct_answer (A/B/C/D), "
                "explanation (str), citation_chunk_id (str)."
            ),
            user_prompt=json.dumps(
                {
                    "num_questions": num_questions,
                    "study_notes": study_notes,
                    "rag_chunks": chunks,
                },
                indent=2,
            ),
        )
        if llm_result and isinstance(llm_result.get("questions"), list):
            valid_questions = []
            chunk_ids = {c.chunk_id for c in rag_index.chunks}
            for question in llm_result["questions"]:
                if not isinstance(question, dict):
                    continue
                options = question.get("options")
                answer = question.get("correct_answer")
                if (
                    isinstance(question.get("question"), str)
                    and question["question"].strip()
                    and isinstance(options, dict)
                    and all(isinstance(options.get(k), str) and options[k].strip() for k in ("A", "B", "C", "D"))
                    and answer in ("A", "B", "C", "D")
                    and question.get("citation_chunk_id") in chunk_ids
                ):
                    question["id"] = f"Q{len(valid_questions) + 1}"
                    valid_questions.append(question)
                if len(valid_questions) >= num_questions:
                    break
            if len(valid_questions) == num_questions:
                return {"mode": "llm", "questions": valid_questions}

        return self._local_create_quiz(
            study_notes, rag_index, num_questions, simulate_unsupported_draft
        )

    def _local_create_quiz(
        self,
        study_notes: dict[str, Any],
        rag_index: SimpleRAGIndex,
        num_questions: int,
        simulate_unsupported_draft: bool,
    ) -> dict[str, Any]:
        """Create deterministic MCQs directly from study notes and RAG chunks."""
        bullets: list[dict[str, str]] = []
        for sec in study_notes.get("sections", []):
            for b in sec.get("bullet_points", []):
                bullets.append(
                    {
                        "heading": sec.get("heading", "Course Concept"),
                        "point": b["point"],
                        "chunk_id": b["citation_chunk_id"],
                    }
                )

        if not bullets and rag_index.chunks:
            for c in rag_index.chunks:
                bullets.append(
                    {"heading": "Course Material", "point": c.text, "chunk_id": c.chunk_id}
                )

        questions: list[dict[str, Any]] = []
        target_grounded = (
            max(1, num_questions - 1)
            if (simulate_unsupported_draft and num_questions >= 2)
            else num_questions
        )

        # Use topic-aware incorrect alternatives. Other course facts are not used
        # as distractors because they may also be true statements.
        option_keys = ["A", "B", "C", "D"]

        for i in range(min(target_grounded, len(bullets))):
            item = bullets[i]
            fact = item["point"].strip()
            heading = item["heading"].strip()
            rag_hits = rag_index.retrieve(fact, top_k=1)
            cited_id = rag_hits[0]["chunk_id"] if rag_hits else item["chunk_id"]
            correct_text = fact if len(fact) <= 180 else fact[:177].rstrip() + "..."

            distractors = [
                f"The material states that this concept is unrelated to {heading}.",
                f"The material describes {heading} as being carried out without the stated concept.",
                f"The material gives the opposite explanation for {heading}.",
            ]

            correct_position = i % 4
            values = distractors[:3]
            values.insert(correct_position, correct_text)
            options = dict(zip(option_keys, values))
            correct_key = option_keys[correct_position]
            questions.append({
                "id": f"Q{i + 1}",
                "question": f"According to the course material on '{heading}', which statement is accurate?",
                "options": options,
                "correct_answer": correct_key,
                "explanation": f"Directly supported by {cited_id}: {correct_text}",
                "citation_chunk_id": cited_id,
            })

        # Pad to the requested count by cycling through available source facts.
        while len(questions) < target_grounded and bullets:
            item = bullets[len(questions) % len(bullets)]
            q_num = len(questions) + 1
            correct_text = item["point"].strip()[:180]
            distractors = [
                f"The material states that this concept is unrelated to {item['heading']}.",
                f"The material describes {item['heading']} as being carried out without the stated concept.",
                f"The material gives the opposite explanation for {item['heading']}.",
            ]
            correct_position = (q_num - 1) % 4
            values = distractors[:]
            values.insert(correct_position, correct_text)
            options = dict(zip(option_keys, values))
            questions.append({
                "id": f"Q{q_num}",
                "question": f"Which key takeaway from '{item['heading']}' is stated in the notes?",
                "options": options,
                "correct_answer": option_keys[correct_position],
                "explanation": f"Supported by {item['chunk_id']}.",
                "citation_chunk_id": item["chunk_id"],
            })

        # Include one deliberate ungrounded draft question when enabled so the
        # Accuracy Reviewer visibly flags and revises it during demos/tests.
        if simulate_unsupported_draft and num_questions >= 2:
            q_num = len(questions) + 1
            questions.append(
                {
                    "id": f"Q{q_num}",
                    "question": (
                        "Which proprietary satellite quantum-GPU hardware does the course "
                        "require to store every generated quiz?"
                    ),
                    "options": {
                        "A": "A mandatory orbital quantum cluster operating at 500 terahertz",
                        "B": "Standard local or cloud Python services",
                        "C": "Offline floppy disk arrays",
                        "D": "Manual chalkboards",
                    },
                    "correct_answer": "A",
                    "explanation": "Draft assumption not verified against the uploaded source.",
                    "citation_chunk_id": "chunk_1",
                }
            )

        return {"mode": "local_extractive", "questions": questions}
