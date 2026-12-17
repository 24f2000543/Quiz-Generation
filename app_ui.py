"""Simple Streamlit UI for the Study Material & Quiz Generator."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

MAIN_API_URL = os.getenv("MAIN_API_URL", "http://127.0.0.1:8000").rstrip("/")
A2A_REVIEWER_URL = os.getenv("A2A_REVIEWER_URL", "http://127.0.0.1:8001").rstrip("/")
SAMPLE_FILE = Path(__file__).resolve().parent / "sample_course_material.txt"

st.set_page_config(
    page_title="Study Material & Quiz Generator",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Study Material & Quiz Generator")
st.caption(
    "Multi-Agent RAG Assistant • Content Analyst + Quiz Creator + A2A Accuracy Reviewer • "
    "n8n Orchestration • Teacher Approval Gate"
)


def _local_client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, trust_env=False)


def check_health(url: str) -> bool:
    try:
        with _local_client(2.0) as client:
            r = client.get(f"{url}/health")
        return r.status_code == 200
    except Exception:
        return False


# --- Sidebar: Service Status & Job History ---
with st.sidebar:
    st.header("System Status")
    main_ok = check_health(MAIN_API_URL)
    a2a_ok = check_health(A2A_REVIEWER_URL)
    st.write(f"{'🟢' if main_ok else '🔴'} Orchestrator API (`:8000`)")
    st.write(f"{'🟢' if a2a_ok else '🔴'} A2A Accuracy Reviewer (`:8001`)")

    if a2a_ok:
        with st.expander("View A2A Agent Card"):
            try:
                with _local_client(2.0) as client:
                    card = client.get(f"{A2A_REVIEWER_URL}/.well-known/agent.json").json()
                st.json(card)
            except Exception as exc:
                st.error(str(exc))

    st.divider()
    st.header("Recent Jobs")
    if main_ok:
        try:
            with _local_client(3.0) as client:
                jobs = client.get(f"{MAIN_API_URL}/api/jobs").json()
            if jobs:
                options = {
                    f"{j['job_id']} | {j['status']} ({j['source_filename']})": j["job_id"]
                    for j in jobs
                }
                selected_label = st.selectbox("Load Existing Job", ["-- Select --"] + list(options.keys()))
                if selected_label != "-- Select --" and st.button("Load Selected Job"):
                    job_id = options[selected_label]
                    with _local_client(5.0) as client:
                        st.session_state["current_job"] = client.get(
                            f"{MAIN_API_URL}/api/jobs/{job_id}"
                        ).json()
            else:
                st.info("No jobs generated yet.")
        except Exception as exc:
            st.warning(f"Could not load jobs: {exc}")

if not main_ok:
    st.error(
        f"Orchestrator API is not reachable at `{MAIN_API_URL}`. "
        "Start everything with `python run_all.py`."
    )
    st.stop()


# --- Step 1: Upload Course Material & Trigger Generation ---
st.header("1. Upload Course Material & Initiate Generation")

col_up, col_cfg = st.columns([2, 1])

with col_up:
    uploaded_file = st.file_uploader(
        "Upload course notes (TXT, MD, or PDF)",
        type=["txt", "md", "pdf"],
    )
    use_sample = st.checkbox(
        "Use built-in sample lecture notes (RAG & Multi-Agent Systems)",
        value=(uploaded_file is None),
    )

with col_cfg:
    topic_focus = st.text_input("Optional Topic Focus", placeholder="e.g., RAG and A2A")
    num_questions = st.slider("Number of Quiz Questions", min_value=2, max_value=10, value=5)
    simulate_unsupported = st.checkbox(
        "Include 1 unsupported draft item (to demo reviewer revision)",
        value=True,
    )

btn_col1, btn_col2 = st.columns(2)
trigger_n8n = btn_col1.button("🚀 Initiate Generation via n8n", use_container_width=True, type="primary")
trigger_direct = btn_col2.button("⚡ Generate Directly", use_container_width=True)

if trigger_n8n or trigger_direct:
    with st.spinner("Running RAG -> Content Analyst -> Quiz Creator -> A2A Accuracy Reviewer..."):
        try:
            if uploaded_file is not None and not use_sample:
                if trigger_n8n and uploaded_file.name.lower().endswith((".txt", ".md")):
                    text_content = uploaded_file.getvalue().decode("utf-8", errors="replace")
                    with _local_client(60.0) as client:
                        resp = client.post(
                            f"{MAIN_API_URL}/api/n8n/initiate",
                            json={
                                "filename": uploaded_file.name,
                                "content": text_content,
                                "topic_focus": topic_focus,
                                "num_questions": num_questions,
                                "simulate_unsupported_draft": simulate_unsupported,
                                "triggered_by": "n8n_webhook",
                            },
                        )
                    data = resp.json()
                    st.session_state["current_job"] = data.get("result", data)
                    st.session_state["n8n_init_mode"] = data.get("initiated_via", "n8n")
                else:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                    form = {
                        "topic_focus": topic_focus,
                        "num_questions": str(num_questions),
                        "simulate_unsupported_draft": str(simulate_unsupported).lower(),
                        "triggered_by": "n8n_upload" if trigger_n8n else "ui_upload",
                    }
                    with _local_client(60.0) as client:
                        resp = client.post(f"{MAIN_API_URL}/api/generate", files=files, data=form)
                    resp.raise_for_status()
                    st.session_state["current_job"] = resp.json()
                    st.session_state["n8n_init_mode"] = "upload"
            else:
                sample_text = SAMPLE_FILE.read_text(encoding="utf-8")
                endpoint = "/api/n8n/initiate" if trigger_n8n else "/api/generate-text"
                with _local_client(60.0) as client:
                    resp = client.post(
                        f"{MAIN_API_URL}{endpoint}",
                        json={
                            "filename": SAMPLE_FILE.name,
                            "content": sample_text,
                            "topic_focus": topic_focus,
                            "num_questions": num_questions,
                            "simulate_unsupported_draft": simulate_unsupported,
                            "triggered_by": "n8n_webhook" if trigger_n8n else "ui_direct",
                        },
                    )
                resp.raise_for_status()
                data = resp.json()
                st.session_state["current_job"] = data.get("result", data)
                st.session_state["n8n_init_mode"] = data.get("initiated_via", "direct")
            st.success("Draft study notes & A2A-reviewed quiz ready for Teacher Approval!")
        except Exception as exc:
            st.error(f"Generation failed: {exc}")


# --- Step 2: Inspect Generated Output ---
job = st.session_state.get("current_job")
if job:
    st.divider()
    st.header(f"2. Review Generated Output (`{job['job_id']}`)")

    status = job["status"]
    if status == "APPROVED_FINALIZED":
        st.success(f"Status: **{status}** — Approved & Stored!")
    elif status == "REJECTED_BY_TEACHER":
        st.error(f"Status: **{status}**")
    else:
        st.warning(f"Status: **{status}** — Teacher approval is required before finalization.")

    m1, m2, m3, m4 = st.columns(4)
    review = job.get("accuracy_review", {})
    m1.metric("RAG Chunks", job.get("num_chunks", 0))
    m2.metric("Quiz Questions", review.get("total_questions", 0))
    m3.metric("Unsupported Found", review.get("unsupported_found", 0))
    m4.metric("A2A Transport", job.get("a2a_metadata", {}).get("transport", "N/A"))

    tab_notes, tab_review, tab_quiz, tab_chunks = st.tabs(
        [
            "📝 Study Notes (RAG Cited)",
            "🔍 A2A Accuracy Review & Revisions",
            "❓ Final Reviewed Quiz",
            "📄 RAG Source Chunks",
        ]
    )

    chunk_lookup = {c["chunk_id"]: c["text"] for c in job.get("rag_chunks", [])}

    with tab_notes:
        notes = job.get("study_notes", {})
        st.subheader(notes.get("title", "Study Notes"))
        st.write(notes.get("summary", ""))
        for sec in notes.get("sections", []):
            st.markdown(f"#### {sec.get('heading', '')}")
            for b in sec.get("bullet_points", []):
                cid = b.get("citation_chunk_id", "")
                st.markdown(f"- {b.get('point', '')} `[{cid}]`")
                if cid in chunk_lookup:
                    with st.expander(f"Evidence from {cid}"):
                        st.write(chunk_lookup[cid])

        if notes.get("key_terms"):
            st.markdown("#### Key Terms")
            for kt in notes["key_terms"]:
                st.markdown(f"- **{kt['term']}**: {kt['definition']} `[{kt['citation_chunk_id']}]`")

    with tab_review:
        st.write("**A2A Call Metadata:**", job.get("a2a_metadata", {}))
        rev_log = review.get("revision_log", [])
        if rev_log:
            st.subheader("Unsupported Questions Identified & Revised")
            for entry in rev_log:
                with st.container(border=True):
                    st.markdown(f"**Question ID:** `{entry['question_id']}` — Status: `{entry['status']}`")
                    st.error(f"**Original Unsupported Question:** {entry['original_question']}")
                    st.caption(f"**Issue Found:** {entry['issue']}")
                    st.success(
                        f"**Revised Grounded Question:** {entry['revised_question']}\n\n"
                        f"**Revised Correct Answer:** {entry['revised_answer']} "
                        f"*(Citation: `{entry['citation_chunk_id']}`, Grounding Score: {entry['new_grounding_score']})*"
                    )
        else:
            st.info("All draft quiz questions passed grounding checks without needing revision.")

    with tab_quiz:
        for q in job.get("final_quiz", {}).get("questions", []):
            badge = "🟡 REVISED" if q.get("review_status") == "REVISED" else "🟢 SUPPORTED"
            with st.container(border=True):
                st.markdown(f"**{q['id']}** ({badge} • Score: `{q.get('grounding_score', 'N/A')}` • Source: `{q.get('citation_chunk_id')}`)")
                st.write(q["question"])
                for k, v in q.get("options", {}).items():
                    prefix = "✅ " if k == q.get("correct_answer") else ""
                    st.write(f"{prefix}**{k}.** {v}")
                st.caption(f"Explanation: {q.get('explanation', '')}")

    with tab_chunks:
        for c in job.get("rag_chunks", []):
            with st.expander(f"{c['chunk_id']} ({c['source_name']})"):
                st.write(c["text"])

    # --- Step 3: Teacher Approval Gate ---
    st.divider()
    st.header("3. Teacher Approval Gate (Required Before Finalization)")

    if job["status"] == "PENDING_TEACHER_APPROVAL":
        with st.form("teacher_approval_form"):
            teacher_name = st.text_input("Teacher Name", value="")
            teacher_token = st.text_input("Teacher Approval Passcode", type="password")
            edited_summary = st.text_area(
                "Edit Study Notes Summary (optional)",
                value=job["study_notes"].get("summary", ""),
            )
            teacher_notes = st.text_input(
                "Teacher Review Comments",
                value="Verified RAG citations and approved revised quiz.",
            )
            c1, c2 = st.columns(2)
            approve_btn = c1.form_submit_button("✅ Approve, Finalize & Store (via n8n)", type="primary", use_container_width=True)
            reject_btn = c2.form_submit_button("❌ Reject Draft", use_container_width=True)

        if approve_btn or reject_btn:
            decision = "approve" if approve_btn else "reject"
            with _local_client(30.0) as client:
                resp = client.post(
                    f"{MAIN_API_URL}/api/jobs/{job['job_id']}/approve",
                    json={
                        "teacher_name": teacher_name,
                        "teacher_token": teacher_token,
                        "decision": decision,
                        "teacher_notes": teacher_notes,
                        "edited_summary": edited_summary,
                    },
                )
            if resp.status_code == 200:
                st.session_state["current_job"] = resp.json()
                st.rerun()
            else:
                st.error(resp.text)

        if st.button("🔒 Test Finalize Without Approval (Verify 403 Gate)"):
            with _local_client(10.0) as client:
                resp = client.post(f"{MAIN_API_URL}/api/jobs/{job['job_id']}/finalize")
            st.error(f"HTTP {resp.status_code}: {resp.json().get('detail')}")

    elif job["status"] == "APPROVED_FINALIZED":
        st.success(
            f"Finalized and approved by **{job['teacher_approval']['teacher_name']}** "
            f"at `{job['teacher_approval']['approved_at']}`."
        )
        storage = job.get("storage_result") or {}
        st.json(storage)
        md_path = storage.get("markdown_path")
        if md_path and Path(md_path).exists():
            st.download_button(
                "⬇️ Download Approved Study Material & Quiz (.md)",
                data=Path(md_path).read_text(encoding="utf-8"),
                file_name=f"{job['job_id']}_approved.md",
                mime="text/markdown",
            )
