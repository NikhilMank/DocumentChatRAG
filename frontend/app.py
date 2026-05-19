import json
import os

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="RAG Document Chat", layout="wide")
st.title("RAG Document Chat")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = set()
if "test_results" not in st.session_state:
    st.session_state.test_results = None


def api_get(path):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


with st.sidebar:
    st.header("Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if st.button("Process Uploaded Files"):
            files_to_send = [
                ("files", (f.name, f.read(), "application/pdf"))
                for f in uploaded_files
            ]
            progress_bar = st.progress(0, text="Uploading...")
            try:
                resp = requests.post(
                    f"{API_BASE}/upload",
                    files=files_to_send,
                    stream=True,
                    timeout=300,
                )
                for line in resp.iter_lines(decode_unicode=True):
                    if line and line.startswith("data: "):
                        data = json.loads(line[6:])
                        t = data.get("type", "")
                        if t == "progress":
                            cur, total = data["current"], data["total"]
                            progress_bar.progress(cur / total, text=f"Processing {cur}/{total}...")
                        elif t == "done":
                            cur, total = data["current"], data["total"]
                            progress_bar.progress(
                                cur / total,
                                text=f"{data['filename']}: {data['chunks']} chunks indexed ({cur}/{total})",
                            )
                            st.session_state.uploaded_files.add(data["filename"])
                        elif t == "error":
                            cur, total = data.get("current", 0), data.get("total", 1)
                            progress_bar.progress(
                                cur / total,
                                text=f"Error: {data.get('filename', '?')} - {data.get('error', '?')}",
                            )
                            st.error(f"{data.get('filename')}: {data.get('error')}")
                        elif t == "complete":
                            progress_bar.progress(1.0, text="Done!")
                            st.success(f"All files processed. Total chunks: {data.get('total_chunks', 0)}")
                progress_bar.empty()
                st.rerun()
            except Exception as e:
                st.error(f"Upload error: {e}")

    st.divider()

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.test_results = None
        st.rerun()

    st.divider()
    st.header("Test Questions")

    if st.button("Run Retrieval Tests"):
        progress_bar = st.progress(0, text="Starting tests...")
        try:
            resp = requests.post(
                f"{API_BASE}/run-tests",
                stream=True,
                timeout=600,
            )
            for line in resp.iter_lines(decode_unicode=True):
                if line and line.startswith("data: "):
                    data = json.loads(line[6:])
                    t = data.get("type", "")
                    if t == "progress":
                        cur, total = data["current"], data["total"]
                        q = data.get("question", "")
                        progress_bar.progress(cur / total, text=f"Answering Q{cur + 1}: {q[:50]}...")
                    elif t == "eval":
                        progress_bar.progress(1.0, text="Evaluating with RAGAS...")
                    elif t == "complete":
                        progress_bar.progress(1.0, text="Done!")
                        st.session_state.test_results = data
                        progress_bar.empty()
                        st.rerun()
        except Exception as e:
            st.error(f"Test error: {e}")

    if st.session_state.test_results:
        tr = st.session_state.test_results
        avgs = tr.get("average_scores", {})
        cols = st.columns(4)
        labels = [("Faithfulness", "faithfulness"), ("Answer Relevancy", "answer_relevancy"),
                  ("Context Precision", "context_precision"), ("Context Recall", "context_recall")]
        for col, (label, key) in zip(cols, labels):
            val = avgs.get(key, 0)
            col.metric(label, f"{val:.0%}")

        for r in tr["results"]:
            with st.expander(f"Q{r['question_id']}: {r['question'][:50]}..."):
                st.markdown(f"**Expected:** {r['expected_answer']}")
                if r.get("answer"):
                    st.markdown(f"**Generated:** {r['answer'][:300]}...")
                if "error" in r:
                    st.error(f"RAGAS error: {r['error']}")
                else:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Faithfulness", f"{r.get('faithfulness', 0):.0%}")
                    c2.metric("Answer Relevancy", f"{r.get('answer_relevancy', 0):.0%}")
                    c3.metric("Context Precision", f"{r.get('context_precision', 0):.0%}")
                    c4.metric("Context Recall", f"{r.get('context_recall', 0):.0%}")
                st.markdown("**Retrieved chunks:**")
                for i, chunk in enumerate(r["retrieved_chunks"]):
                    st.text(f"{i+1}. {chunk[:200]}...")
    else:
        test_q = api_get("/test-questions")
        if test_q:
            for q in test_q["questions"]:
                st.info(f"Q{q['id']}: {q['question']}")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**{s['filename']}** (Page {s['page']}): "
                        f"{s['text']}..."
                    )

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        sources = []
        try:
            resp = requests.post(
                f"{API_BASE}/chat",
                json={"message": prompt, "history": history},
                stream=True,
                timeout=60,
            )
            for line in resp.iter_lines(decode_unicode=True):
                if line and line.startswith("data: "):
                    data = json.loads(line[6:])
                    if "token" in data:
                        full_answer += data["token"]
                        placeholder.markdown(full_answer + "▌")
                    elif "done" in data:
                        if "sources" in data:
                            sources = data["sources"]
                        if "answer" in data:
                            full_answer = data["answer"]
                        break

            placeholder.markdown(full_answer)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(
                            f"**{s['filename']}** (Page {s['page']}): "
                            f"{s['text']}..."
                        )

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_answer,
                "sources": sources,
            })
        except Exception as e:
            placeholder.error(f"Error: {e}")
