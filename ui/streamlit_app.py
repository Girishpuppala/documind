"""DocuMind web UI: ask questions about your documents and see clickable sources.

Run:  streamlit run ui/streamlit_app.py   (expects the API at API_URL, default http://localhost:8000)
"""

import json
import os
import re

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("DOCUMIND_API_KEY")
HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")


def api(method: str, path: str, **kw) -> httpx.Response:
    return httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=300, **kw)


def error_text(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("error") or body.get("detail") or body
        return err.get("message", str(err)) if isinstance(err, dict) else str(err)
    except ValueError:
        return r.text[:300]


@st.cache_data(ttl=30)
def load_providers() -> list[dict]:
    return api("GET", "/providers").json()


def link_citations(answer: str, n_sources: int, key: str) -> str:
    """Turn [2] into a link that jumps to source 2 below the answer."""
    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        return "".join(f"[[{n}]](#src-{key}-{n})" if 1 <= n <= n_sources else f"[{n}]" for n in nums)
    return re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", repl, answer)


def show_sources(sources: list[dict], cited_numbers: set[int], key: str) -> None:
    st.markdown("**Sources**")
    for s in sources:
        n = s["number"]
        st.markdown(f"<a id='src-{key}-{n}'></a>", unsafe_allow_html=True)
        page = f", page {s['page']}" if s.get("page") else ""
        flag = "" if n in cited_numbers else " · not cited"
        with st.expander(f"[{n}] {s['title']} ({s['source']}{page}){flag}", expanded=n in cited_numbers):
            st.write(s["text"])
            st.caption(" · ".join(f"{k} {v:.3f}" for k, v in s.get("scores", {}).items()))


_MARKER = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")
_PENDING = re.compile(r"\s*(\[[\d,;\s]*)?$")  # text that might be the start of a [n] marker


def strip_citations(answer: str) -> str:
    """Remove [1], [2][3], [1, 4] markers for when sources are hidden."""
    return _MARKER.sub("", answer)


def hide_markers(chunks):
    """Stream text without [n] markers. A marker can arrive split across chunks ("[" then "2]"),
    so anything that might be the start of one is held back until it's complete."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        cut = _PENDING.search(buf).start()
        ready, buf = buf[:cut], buf[cut:]
        if ready:
            yield strip_citations(ready)
    if buf:
        yield strip_citations(buf)


def sources_visible() -> bool:
    return st.session_state.get("show_sources", True)


def show_answer(entry: dict, key: str) -> None:
    if sources_visible():
        st.markdown(link_citations(entry["answer"], len(entry["sources"]), key))
    else:
        st.markdown(strip_citations(entry["answer"]))
    meta = dict(entry.get("meta", {}))
    if not sources_visible():
        meta.pop("warning", None)  # about cited sources, which are hidden
    if meta:
        st.caption(" · ".join(f"{k}: {v}" for k, v in meta.items()))
    if entry["sources"] and sources_visible():
        show_sources(entry["sources"], {c["number"] for c in entry["citations"]}, key)


# ---------------------------------------------------------------------------
# Sidebar: settings and documents
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📄 DocuMind")
    try:
        health = api("GET", "/health").json()
        st.success(f"API connected · {health['chunks']} chunks indexed")
    except Exception as e:  # API down: say so plainly and stop
        st.error(f"Can't reach the API at {API_URL}.\n\n{e}")
        st.stop()

    providers = load_providers()
    names = [p["name"] for p in providers]
    labels = {p["name"]: f"{p['name']}{'' if p['configured'] else ' (not configured)'}" for p in providers}
    configured = [p["name"] for p in providers if p["configured"]]
    provider = st.selectbox("Model provider", names, format_func=labels.get,
                            index=names.index(configured[0]) if configured else 0)
    default_model = next(p["default_model"] for p in providers if p["name"] == provider)
    model = st.text_input("Model", placeholder=default_model) or None
    with st.expander("Retrieval settings"):
        mode = st.radio("Search", ["hybrid", "vector", "keyword"], horizontal=True)
        rerank = st.toggle("Rerank results", value=True)
        top_k = st.slider("Sources given to the model", 1, 10, 5)
    st.toggle("Show sources", value=True, key="show_sources",
              help="Show the source passages and [1]-style citation markers under each answer")

    st.divider()
    st.subheader("Documents")
    uploads = st.file_uploader("Add documents", type=["pdf", "md", "txt", "html", "htm"], accept_multiple_files=True)
    if uploads and st.button("Upload and index", type="primary"):
        with st.spinner("Chunking and embedding…"):
            r = api("POST", "/documents", files=[("files", (f.name, f.getvalue())) for f in uploads])
        if r.status_code == 200:
            for res in r.json():
                if res["status"] == "failed":
                    st.warning(f"{res['file']}: {res['error']}")
                else:
                    st.toast(f"{res['file']}: {res['status']} ({res['chunks']} chunks)")
        else:
            st.error(error_text(r))


# ---------------------------------------------------------------------------
# Main: ask questions
# ---------------------------------------------------------------------------

st.header("Ask your documents")
if "history" not in st.session_state:
    st.session_state.history = []

for i, entry in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        show_answer(entry, key=str(i))

question = st.chat_input("Ask a question about your documents")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        state: dict = {"sources": [], "citations": [], "done": {}, "error": None}
        body = {"question": question, "provider": provider, "model": model, "mode": mode,
                "rerank": rerank, "top_k": top_k, "stream": True}

        def deltas():
            with httpx.stream("POST", f"{API_URL}/ask", json=body, headers=HEADERS, timeout=300) as r:
                if r.status_code != 200:
                    r.read()
                    state["error"] = error_text(r)
                    return
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if event["type"] == "sources":
                        state["sources"] = event["sources"]
                    elif event["type"] == "delta":
                        yield event["delta"]
                    elif event["type"] == "done":
                        state["done"] = event
                    elif event["type"] == "error":
                        state["error"] = event["error"]["message"]

        raw: list[str] = []

        def recorded():
            for d in deltas():
                raw.append(d)
                yield d

        placeholder = st.empty()
        with placeholder.container():
            st.write_stream(recorded() if sources_visible() else hide_markers(recorded()))
        answer = "".join(raw)
        if state["error"]:
            st.error(state["error"])
        else:
            done = state["done"]
            usage = done.get("usage", {})
            entry = {
                "question": question, "answer": answer, "sources": state["sources"],
                "citations": done.get("citations", []),
                "meta": {"provider": provider, "latency": f"{done.get('latency', {}).get('total_ms', '?')} ms",
                         "tokens": f"{usage.get('input_tokens') or 0} in / {usage.get('output_tokens') or 0} out"},
            }
            if done.get("invalid_citations"):
                entry["meta"]["warning"] = f"cited missing sources {done['invalid_citations']}"
            st.session_state.history.append(entry)
            placeholder.empty()  # re-draw with clickable citations
            show_answer(entry, key=str(len(st.session_state.history) - 1))
