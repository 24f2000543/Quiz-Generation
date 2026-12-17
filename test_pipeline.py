"""End-to-end tests for RAG, A2A Accuracy Reviewer, Approval Gate, and Storage."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import main_api
from a2a_reviewer import app as a2a_app
from rag import SimpleRAGIndex, chunk_text

SAMPLE_TEXT = Path(__file__).resolve().parent.joinpath("sample_course_material.txt").read_text(
    encoding="utf-8"
)


def test_rag_chunking_and_retrieval():
    chunks = chunk_text(SAMPLE_TEXT, source_name="sample.txt", chunk_size=80, overlap=15)
    assert len(chunks) >= 3
    index = SimpleRAGIndex(chunks)
    hits = index.retrieve("How does RAG reduce hallucinations?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["score"] > 0
    assert "hallucinat" in hits[0]["text"].lower() or "rag" in hits[0]["text"].lower()


def test_a2a_agent_card_and_unsupported_revision():
    client = TestClient(a2a_app)
    card_resp = client.get("/.well-known/agent.json")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["name"] == "Accuracy Reviewer Agent"
    assert any(skill["id"] == "verify_and_revise_quiz" for skill in card["skills"])

    chunks = [
        {
            "chunk_id": "chunk_1",
            "source_name": "sample.txt",
            "text": "Retrieval-Augmented Generation combines retrieval with a generative model to cite verified chunks.",
        }
    ]
    draft_quiz = {
        "questions": [
            {
                "id": "Q1",
                "question": "What does RAG combine with a generative model?",
                "options": {
                    "A": "Retrieval from verified chunks",
                    "B": "Random guessing",
                    "C": "Offline chalkboards",
                    "D": "Satellite lasers",
                },
                "correct_answer": "A",
                "citation_chunk_id": "chunk_1",
            },
            {
                "id": "Q2",
                "question": "Which proprietary quantum satellite cluster does RAG mandate?",
                "options": {
                    "A": "A 500 THz orbital quantum cluster",
                    "B": "Local Python libraries",
                    "C": "Text files",
                    "D": "Vector search",
                },
                "correct_answer": "A",
                "citation_chunk_id": "chunk_1",
            },
        ]
    }
    rpc_resp = client.post(
        "/a2a",
        json={
            "jsonrpc": "2.0",
            "id": "req-1",
            "method": "tasks/send",
            "params": {
                "id": "task-1",
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "type": "data",
                            "data": {
                                "study_notes": {"sections": []},
                                "draft_quiz": draft_quiz,
                                "rag_chunks": chunks,
                            },
                        }
                    ],
                },
            },
        },
    )
    assert rpc_resp.status_code == 200
    body = rpc_resp.json()
    assert body["result"]["status"]["state"] == "completed"
    report = body["result"]["artifacts"][0]["parts"][0]["data"]

    assert report["unsupported_found"] == 1
    assert report["revised_count"] == 1
    assert report["revision_log"][0]["question_id"] == "Q2"
    revised_q2 = report["reviewed_quiz"]["questions"][1]
    assert revised_q2["review_status"] == "REVISED"
    assert revised_q2["grounding_score"] >= 0.35


def test_full_pipeline_teacher_approval_gate_and_storage(tmp_path, monkeypatch):
    # Isolate job/output directories for clean test execution
    monkeypatch.setattr(main_api, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_api, "APPROVED_DIR", tmp_path / "approved_outputs")
    main_api.JOBS_DIR.mkdir()
    main_api.APPROVED_DIR.mkdir()

    # Route A2A HTTP call in main_api to in-memory TestClient for a2a_app
    a2a_client = TestClient(a2a_app)

    class MockHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            path = "/" + url.split(":8001/", 1)[1]
            return a2a_client.get(path)

        def post(self, url, json=None):
            path = "/" + url.split(":8001/", 1)[1]
            return a2a_client.post(path, json=json)

    monkeypatch.setattr(main_api.httpx, "Client", MockHttpxClient)

    api_client = TestClient(main_api.app)

    # 1. Initiate generation (via n8n simulator endpoint)
    gen_resp = api_client.post(
        "/api/n8n/initiate",
        json={
            "filename": "lecture4.txt",
            "content": SAMPLE_TEXT,
            "topic_focus": "RAG and A2A",
            "num_questions": 4,
            "simulate_unsupported_draft": True,
        },
    )
    assert gen_resp.status_code == 200
    job = gen_resp.json()["result"]
    job_id = job["job_id"]

    assert job["status"] == "PENDING_TEACHER_APPROVAL"
    assert job["a2a_metadata"]["transport"] == "A2A HTTP JSON-RPC"
    assert job["accuracy_review"]["unsupported_found"] >= 1
    assert len(job["final_quiz"]["questions"]) == 4

    # 2. Verify finalization is blocked BEFORE teacher approval
    blocked_resp = api_client.post(f"/api/jobs/{job_id}/finalize")
    assert blocked_resp.status_code == 403

    # 3. Teacher approves & stores output
    approve_resp = api_client.post(
        f"/api/jobs/{job_id}/approve",
        json={
            "teacher_name": "Prof. Rao",
            "teacher_token": main_api.TEACHER_APPROVAL_TOKEN,
            "decision": "approve",
            "teacher_notes": "All citations checked.",
        },
    )
    assert approve_resp.status_code == 200
    approved_job = approve_resp.json()
    assert approved_job["status"] == "APPROVED_FINALIZED"
    assert Path(approved_job["storage_result"]["json_path"]).exists()
    assert Path(approved_job["storage_result"]["markdown_path"]).exists()

    # 4. Finalize endpoint now succeeds
    fin_resp = api_client.post(f"/api/jobs/{job_id}/finalize")
    assert fin_resp.status_code == 200


def test_teacher_passcode_and_repeat_decision_are_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(main_api, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_api, "APPROVED_DIR", tmp_path / "approved")
    main_api.JOBS_DIR.mkdir()
    main_api.APPROVED_DIR.mkdir()
    monkeypatch.setattr(main_api, "A2A_REVIEWER_URL", "http://127.0.0.1:8001")
    a2a_client = TestClient(a2a_app)

    class MockHttpxClient:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def get(self, url): return a2a_client.get("/" + url.split(":8001/", 1)[1])
        def post(self, url, json=None): return a2a_client.post("/" + url.split(":8001/", 1)[1], json=json)

    monkeypatch.setattr(main_api.httpx, "Client", MockHttpxClient)
    client = TestClient(main_api.app)
    response = client.post("/api/generate-text", json={"filename":"test.txt", "content":SAMPLE_TEXT, "num_questions":3, "simulate_unsupported_draft":False})
    job_id = response.json()["job_id"]
    bad = client.post(f"/api/jobs/{job_id}/approve", json={"teacher_name":"Teacher", "teacher_token":"wrong", "decision":"approve"})
    assert bad.status_code == 401
    good = client.post(f"/api/jobs/{job_id}/approve", json={"teacher_name":"Teacher", "teacher_token":main_api.TEACHER_APPROVAL_TOKEN, "decision":"approve"})
    assert good.status_code == 200
    repeat = client.post(f"/api/jobs/{job_id}/approve", json={"teacher_name":"Teacher", "teacher_token":main_api.TEACHER_APPROVAL_TOKEN, "decision":"reject"})
    assert repeat.status_code == 409


def test_text_input_validation():
    client = TestClient(main_api.app)
    empty = client.post("/api/generate-text", json={"filename":"x.txt", "content":"   "})
    assert empty.status_code == 400
    too_many = client.post("/api/generate-text", json={"filename":"x.txt", "content":SAMPLE_TEXT, "num_questions":99})
    assert too_many.status_code == 422


def test_local_quiz_varies_correct_answer_positions():
    from agents import QuizCreatorAgent
    chunks = chunk_text(SAMPLE_TEXT, source_name="sample.txt")
    index = SimpleRAGIndex(chunks)
    notes = main_api.content_analyst.analyze(index)
    quiz = QuizCreatorAgent()._local_create_quiz(notes, index, 4, False)
    answers = [q["correct_answer"] for q in quiz["questions"]]
    assert len(set(answers)) > 1
    for q in quiz["questions"]:
        assert set(q["options"]) == {"A", "B", "C", "D"}
        assert q["options"][q["correct_answer"]]
