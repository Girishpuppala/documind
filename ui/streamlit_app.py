"""DocuMind web UI: ask questions about your documents, get answers with clickable sources.

Run:  streamlit run ui/streamlit_app.py   (expects the API at API_URL, default http://localhost:8000)
"""

import html
import json
import os
import re
import secrets

import httpx
import streamlit as st

# API_HOST is what Render provides (a bare host name); API_URL is used everywhere else.
API_URL = (os.getenv("API_URL") or (f"https://{os.environ['API_HOST']}" if os.getenv("API_HOST")
                                    else "http://localhost:8000")).rstrip("/")
API_KEY = os.getenv("DOCUMIND_API_KEY")
HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

st.set_page_config(page_title="DocuMind", page_icon="📘", layout="centered", initial_sidebar_state="collapsed")

# Pass the visitor's IP to the API, so its rate limits apply per visitor rather than to
# this UI server as a whole.
_visitor_ip = getattr(st.context, "ip_address", None)
if isinstance(_visitor_ip, str) and _visitor_ip:
    HEADERS = {**HEADERS, "X-Forwarded-For": _visitor_ip}

# A random id for this browser session. When private uploads are on, the API shows each
# visitor only their own files; this id is how it tells visitors apart. A page refresh starts
# a new session.
if "visitor_session" not in st.session_state:
    st.session_state.visitor_session = secrets.token_urlsafe(24)
HEADERS = {**HEADERS, "X-DocuMind-Session": st.session_state.visitor_session}

DOC_SUGGESTIONS = [
    "Summarize this document",
    "What are the key points?",
    "What dates, deadlines or numbers does it mention?",
    "What's unclear or missing in it?",
]

USCIS_SUGGESTIONS = [
    "When can I apply for post-completion OPT?",
    "How many days of unemployment are allowed on OPT?",
    "Who qualifies for the 24-month STEM OPT extension?",
    "When can an employer file an H-1B cap petition?",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
button, input, textarea, label { font-family: 'Inter', system-ui, sans-serif !important; }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebarCollapsedControl"], footer, #MainMenu { display: none !important; }
[data-testid="stAppViewContainer"] { background: #F8FAFC; }
.block-container { max-width: 820px; padding-top: 1.25rem; padding-bottom: 8rem; }

/* top bar */
.brand { display: flex; align-items: center; gap: 10px; }
.brand .logo { width: 34px; height: 34px; border-radius: 10px; background: linear-gradient(135deg, #0F766E, #14B8A6);
  color: #fff; font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: 17px; }
.brand .name { font-weight: 700; font-size: 17px; color: #0F172A; line-height: 1.1; }
.brand .tag { font-size: 12px; color: #64748B; }
.st-key-topbar [data-testid="stButton"] button, .st-key-topbar [data-testid="stPopover"] button {
  border-radius: 999px; border: 1px solid #E2E8F0; background: #fff; color: #334155; font-size: 13px; padding: 4px 12px; min-height: 34px; }

/* empty state */
.hero { text-align: center; margin: 9vh 0 22px; }
.hero h1 { font-size: 30px; font-weight: 700; color: #0F172A; letter-spacing: -0.02em; margin: 0 0 8px; padding: 0; }
.hero p { color: #64748B; font-size: 15px; margin: 0 0 14px; }
.pill { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; color: #0F766E; background: #F0FDFA;
  border: 1px solid #CCFBF1; padding: 4px 11px; border-radius: 999px; }
.pill .dot { width: 6px; height: 6px; border-radius: 50%; background: #14B8A6; }
.st-key-suggest [data-testid="stButton"] button { width: 100%; text-align: left; justify-content: flex-start; background: #fff;
  border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 16px; min-height: 78px; color: #0F172A; font-size: 14px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.st-key-suggest [data-testid="stButton"] button:hover { border-color: #14B8A6; color: #0F766E; background: #F0FDFA; }
.st-key-suggest [data-testid="stButton"] button > div, .st-key-suggest [data-testid="stButton"] [data-testid="stMarkdownContainer"] {
  justify-content: flex-start; text-align: left; width: 100%; }
.st-key-suggest [data-testid="stButton"] button p { text-align: left; font-weight: 500; white-space: normal;
  overflow: visible; text-overflow: clip; line-height: 1.4; }

/* conversation */
.q { margin: 22px 0 10px auto; width: fit-content; max-width: 80%; background: #0F766E; color: #fff; padding: 10px 15px;
  border-radius: 18px 18px 4px 18px; font-size: 15px; line-height: 1.5; }
[class*="st-key-answer"] { background: #fff; border: 1px solid #E2E8F0; border-radius: 16px; padding: 16px 18px 12px;
  box-shadow: 0 1px 3px rgba(15,23,42,.05); }
[class*="st-key-answer"] p, [class*="st-key-answer"] li { font-size: 15px; line-height: 1.65; color: #1E293B; }
a.cite { display: inline-flex; align-items: center; justify-content: center; min-width: 18px; height: 18px; padding: 0 5px;
  margin: 0 1px; font-size: 11px; font-weight: 600; color: #115E59 !important; background: #CCFBF1; border-radius: 9px;
  text-decoration: none !important; vertical-align: 2px; }
a.cite:hover { background: #99F6E4; }
.notfound { border: 1px solid #FDE68A; background: #FFFBEB; border-radius: 12px; padding: 12px 14px; color: #92400E; font-size: 14px; }
.notfound b { display: block; margin-bottom: 2px; }
[class*="st-key-webans-"] { background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 12px; padding: 12px 14px 8px;
  margin-top: 10px; }
[class*="st-key-webans-"] p, [class*="st-key-webans-"] li { font-size: 14.5px; color: #1E293B; }
.webhead { font-size: 13px; font-weight: 600; color: #1D4ED8; margin-bottom: 4px; }
.webhead span { font-weight: 400; color: #475569; }
a.webcite { display: inline-flex; align-items: center; justify-content: center; min-width: 18px; height: 18px; padding: 0 5px;
  margin: 0 1px; border-radius: 9px; background: #DBEAFE; color: #1D4ED8 !important; font-size: 11px; font-weight: 600;
  text-decoration: none; vertical-align: 1px; }
.websrc { font-size: 13px; margin: 6px 0 2px; padding-left: 0; list-style: none; }
.websrc li { margin: 3px 0; }
.websrc a { color: #1D4ED8; text-decoration: none; }
.websrc small { color: #64748B; }
.webnote { font-size: 12px; color: #64748B; margin-top: 6px; }
mark.unsup { background: #FEF3C7; color: inherit; border-bottom: 2px dotted #D97706; padding: 0 1px; }
.checkline { font-size: 12.5px; margin-top: 8px; line-height: 1.5; }
.checkline.ok { color: #047857; } .checkline.warn { color: #B45309; } .checkline.route { color: #475569; }
.checkline ul { margin: 2px 0 0 18px; padding: 0; }
.tl { background: #fff; border: 1px solid #E2E8F0; border-radius: 16px; padding: 16px 18px; margin: 6px 0 14px; }
.tl h3 { font-size: 17px; margin: 0 0 2px; color: #0F172A; }
.tl .sub { font-size: 13px; color: #64748B; margin-bottom: 10px; }
.tl .row { display: flex; gap: 12px; padding: 10px 0; border-top: 1px solid #F1F5F9; }
.tl .when { flex: 0 0 165px; font-size: 13px; font-weight: 600; color: #0F766E; }
.tl .what { flex: 1; min-width: 0; }
.tl .when small { display: block; font-weight: 500; color: #64748B; }
.tl .what b { font-size: 14px; color: #0F172A; }
.tl .what p { font-size: 13px; color: #334155; margin: 2px 0 4px; }
.tl .badge { display: inline-block; font-size: 11px; font-weight: 600; border-radius: 9px; padding: 1px 8px; margin-left: 6px; }
.tl .now { background: #FEF3C7; color: #92400E; } .tl .upcoming { background: #CCFBF1; color: #115E59; }
.tl .past { background: #F1F5F9; color: #64748B; } .tl .est { background: #EDE9FE; color: #5B21B6; }
.tl details { font-size: 12.5px; color: #475569; } .tl summary { cursor: pointer; color: #0F766E; }
.tl blockquote { margin: 4px 0 0; padding: 6px 10px; border-left: 3px solid #99F6E4; background: #F8FAFC; }
.tl.past-row { opacity: .6; }
.meta { font-size: 12px; color: #94A3B8; margin: 4px 0 2px; }
.srclabel { font-size: 12px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: .05em; margin: 12px 0 6px; }

/* source cards */
details.src { border: 1px solid #E2E8F0; border-radius: 12px; background: #fff; margin: 6px 0; scroll-margin-top: 80px; }
details.src[open] { border-color: #99F6E4; box-shadow: 0 0 0 3px #F0FDFA; }
details.src summary { list-style: none; cursor: pointer; padding: 10px 12px; display: flex; gap: 10px; align-items: flex-start; }
details.src summary::-webkit-details-marker { display: none; }
details.src .num { flex: none; width: 22px; height: 22px; border-radius: 7px; background: #F0FDFA; color: #0F766E;
  font-size: 12px; font-weight: 700; display: flex; align-items: center; justify-content: center; margin-top: 1px; }
details.src .where b { display: block; font-size: 14px; font-weight: 600; color: #0F172A; line-height: 1.35; }
details.src .where small { display: block; font-size: 12px; color: #64748B; margin-top: 2px; }
details.src .chev { margin-left: auto; color: #94A3B8; font-size: 12px; transition: transform .15s; margin-top: 3px; }
details.src[open] .chev { transform: rotate(180deg); }
details.src .body { padding: 0 16px 14px 44px; font-size: 14px; line-height: 1.65; color: #334155;
  max-height: 340px; overflow-y: auto; }
details.src .body .ctx { color: #94A3B8; }
details.src .path { font-size: 12px; color: #94A3B8; margin-bottom: 6px; }
details.src mark { background: #FEF3C7; color: inherit; padding: 1px 2px; border-radius: 3px; }
details.more > summary { font-size: 13px; color: #64748B; cursor: pointer; margin: 8px 0 2px; list-style: none; }
details.more > summary::-webkit-details-marker { display: none; }

/* "asking about" chip */
.scope { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; color: #0F766E; background: #F0FDFA;
  border: 1px solid #99F6E4; padding: 6px 12px; border-radius: 999px; }
.scope b { color: #134E4A; font-weight: 600; }
.st-key-scopebar { margin: 4px 0 6px; }
.st-key-scopebar [data-testid="stButton"] button { border-radius: 999px; font-size: 12px; min-height: 30px; padding: 2px 10px;
  border: 1px solid #E2E8F0; background: #fff; color: #475569; }
.cutoff { font-size: 13px; color: #B45309; margin-top: 6px; }

/* input + footer */
[data-testid="stChatInput"] { border-radius: 16px; }
[data-testid="stBottomBlockContainer"] { background: linear-gradient(to top, #F8FAFC 75%, rgba(248,250,252,0)); }
.disclaimer { font-size: 12px; color: #94A3B8; text-align: center; margin-top: 28px; }
.typing { display: inline-flex; gap: 8px; align-items: center; color: #64748B; font-size: 14px; }
.typing i { width: 6px; height: 6px; border-radius: 50%; background: #14B8A6; display: inline-block; animation: blink 1.2s infinite both; }
.typing i:nth-child(2) { animation-delay: .2s; } .typing i:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 80%, 100% { opacity: .2; } 40% { opacity: 1; } }
</style>
"""

# ---------------------------------------------------------------------------
# Talking to the API
# ---------------------------------------------------------------------------


def api(method: str, path: str, **kw) -> httpx.Response:
    return httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=300, **kw)


def error_text(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("error") or body.get("detail") or body
        return err.get("message", str(err)) if isinstance(err, dict) else str(err)
    except ValueError:
        return r.text[:300]


@st.cache_data(ttl=30, show_spinner=False)
def load_status(visitor_session: str) -> dict:
    """Cached per visitor: with private uploads, each visitor's document list is their own."""
    health = api("GET", "/health").json()
    docs = api("GET", "/documents").json()
    providers = api("GET", "/providers").json()
    return {"health": health, "docs": docs, "providers": providers}


# ---------------------------------------------------------------------------
# Formatting answers and sources
# ---------------------------------------------------------------------------

_MARKER = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")
_MARKER_GROUP = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_PENDING = re.compile(r"\s*(\[[\d,;\s]*)?$")  # text that might be the start of a [n] marker
_STOP = {"that", "this", "with", "from", "have", "will", "your", "they", "their", "which", "there", "would",
         "about", "after", "before", "under", "must", "may", "also", "been", "were", "than", "then", "into"}


def strip_citations(answer: str) -> str:
    return _MARKER.sub("", answer)


def hide_markers(chunks):
    """Stream text without [n] markers; they become chips once the answer is complete. A marker
    can arrive split across chunks ("[" then "2]"), so a possible start is held back."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        cut = _PENDING.search(buf).start()
        ready, buf = buf[:cut], buf[cut:]
        if ready:
            yield strip_citations(ready)
    if buf:
        yield strip_citations(buf)


def with_chips(answer: str, n_sources: int, key: str, unsupported: list[str] = ()) -> str:
    """[2] -> a small numbered chip that jumps to source 2. Raw HTML from the model is escaped.
    Sentences the self-check couldn't find in the sources are highlighted."""
    # Some models (e.g. gpt-oss) cite as 【2†L13-L16】: show those as [2] too
    answer = re.sub(r"【\s*(\d+(?:\s*[,;]\s*\d+)*)\s*(?:†[^】]*)?】", r"[\1]", answer)
    safe = answer.replace("<", "&lt;")
    for sentence in unsupported:
        esc = sentence.replace("<", "&lt;")
        safe = safe.replace(esc, f'<mark class="unsup" title="Not found in the cited source">{esc}</mark>', 1)

    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        return "".join(f'<a class="cite" href="#src-{key}-{n}" title="Source {n}">{n}</a>'
                       if 1 <= n <= n_sources else "" for n in nums)
    return _MARKER_GROUP.sub(repl, safe)


def check_lines(entry: dict) -> str:
    """One or two short lines under an answer: the self-check result and, with Auto, the route taken."""
    v, route, out = entry.get("verification") or {}, entry.get("route") or {}, []
    names = {"groq": "The free model (Groq)", "anthropic": "Claude", "openai": "OpenAI", "ollama": "Ollama"}
    if route:
        if route.get("escalated"):
            out.append(f'<div class="checkline route">↪ {html.escape(names.get(route["steps"][0]["provider"], "The first model"))} '
                       f'was tried first; {html.escape(route.get("why", ""))}, so Claude answered.</div>')
        else:
            out.append('<div class="checkline route">Answered by the free model (Groq).</div>')
    if v.get("checked"):
        if v.get("ok"):
            out.append('<div class="checkline ok">✓ Checked against its sources</div>')
        else:
            if v.get("unsupported"):
                n = len(v["unsupported"])
                out.append(f'<div class="checkline warn">⚠ The highlighted sentence{"s" if n != 1 else ""} '
                           f'{"weren" if n != 1 else "wasn"}\'t found in the cited sources. Check before relying on '
                           f'{"them" if n != 1 else "it"}.</div>')
            if v.get("missing"):
                items = "".join(f"<li>{html.escape(m)}</li>" for m in v["missing"])
                out.append(f'<div class="checkline warn">⚠ The sources also mention:<ul>{items}</ul></div>')
    return "".join(out)


def highlight(text: str, answer: str) -> str:
    """Escape the passage and highlight the sentence(s) the answer drew on most."""
    words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", answer)} - _STOP
    numbers = set(re.findall(r"\b\d+\b", answer))
    parts = re.split(r"(?<=[.;])\s+", text)

    def score(s: str) -> int:
        low = s.lower()
        return (sum(1 for w in words if w in low)
                + 2 * sum(1 for n in numbers if re.search(rf"\b{n}\b", s)))

    scores = [score(p) for p in parts]
    best = max(scores, default=0)
    marked = sorted(range(len(parts)), key=lambda i: -scores[i])[:2] if best >= 4 else []
    out = []
    for i, p in enumerate(parts):
        esc = html.escape(p).replace("\n\n", "<br><br>")
        out.append(f"<mark>{esc}</mark>" if i in marked and scores[i] >= max(4, best * 0.6) else esc)
    return " ".join(out)


def short_title(title: str) -> str:
    return re.sub(r"\s*[|_]\s*USCIS$", "", title).strip()


def source_card(s: dict, key: str, answer: str) -> str:
    parts = [p for p in (s.get("section") or "").split(" › ") if p]
    heading = parts[-1] if parts else short_title(s["title"])
    context = [parts[-2]] if len(parts) > 1 else []
    if s.get("page"):
        context.append(f"page {s['page']}")
    if short_title(s["title"]) not in context:
        context.append(short_title(s["title"]))
    before = f'<span class="ctx">…{html.escape(s["context_before"])} </span>' if s.get("context_before") else ""
    after = f'<span class="ctx"> {html.escape(s["context_after"])}…</span>' if s.get("context_after") else ""
    path = f'<div class="path">{html.escape(" › ".join(parts))}</div>' if parts else ""
    return (f'<details class="src" id="src-{key}-{s["number"]}"><summary><span class="num">{s["number"]}</span>'
            f'<span class="where"><b>{html.escape(heading)}</b><small>{html.escape(" · ".join(context))}</small></span>'
            f'<span class="chev">▼</span></summary><div class="body">{path}{before}{highlight(s["text"], answer)}{after}'
            f'</div></details>')


def with_web_chips(answer: str, sources: list[dict]) -> str:
    """[2] -> a small numbered chip that opens web source 2 in a new tab."""
    urls = {s["number"]: s["url"] for s in sources}
    safe = answer.replace("<", "&lt;")

    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        return "".join(f'<a class="webcite" href="{html.escape(urls[n])}" target="_blank" rel="noopener" '
                       f'title="Open source {n}">{n}</a>' for n in nums if n in urls)
    return _MARKER_GROUP.sub(repl, safe)


def show_web(entry: dict, key: str) -> None:
    """The web search fallback: kept visibly apart from answers from the documents."""
    web = entry["web"]
    with st.container(key=f"webans-{key}"):
        if web.get("error"):
            st.html(f'<div class="webhead">🌐 Web search didn\'t work <span>· {html.escape(web["error"])}</span></div>')
            return
        st.html(f'<div class="webhead">🌐 Not in {html.escape(corpus or "the documents")} · '
                f'<span>From official websites</span></div>')
        if not web.get("found"):
            st.markdown("Official websites didn't have a clear answer either.")
            return
        st.markdown(with_web_chips(web["answer"], web["sources"]), unsafe_allow_html=True)
        items = "".join(
            f'<li>{s["number"]}. <a href="{html.escape(s["url"])}" target="_blank" rel="noopener">'
            f'{html.escape(s["title"])}</a> <small>{html.escape(s["url"].split("/")[2])}'
            f'{" · " + html.escape(s["page_age"]) if s.get("page_age") else ""}</small></li>' for s in web["sources"])
        meta = ""
        if st.session_state.get("show_details", False):
            cost = (web.get("usage") or {}).get("cost_usd")
            meta = (f' · {web.get("searches", 0)} search{"es" if web.get("searches") != 1 else ""} · '
                    f'{web.get("latency_ms", 0) / 1000:.1f} s{f" · ${cost:.4f}" if cost is not None else ""}')
        st.html(f'<ul class="websrc">{items}</ul><div class="webnote">Web pages change. Open the linked page '
                f'before relying on it{meta}.</div>')


def fmt_day(iso: str) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    return f"{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][m - 1]} {d}, {y}"


def show_timeline(items: list[dict], inputs: dict) -> None:
    """The student's own OPT dates, each with its rule quoted from the manual."""
    rows = []
    for it in items:
        when = fmt_day(it["date"]) + (f" – {fmt_day(it['end'])}" if it.get("end") else "")
        n = it.get("days_away")
        badge = {"now": f"open now · {n} day{'s' if n != 1 else ''} left" if n is not None else "open now",
                 "upcoming": f"in {n} day{'s' if n != 1 else ''}" if n is not None else "from this date",
                 "past": "passed" if n is not None else "in effect"}[it["status"]]
        est = '<span class="badge est">estimated</span>' if it.get("estimated") else ""
        rows.append(
            f'<div class="row{" past-row" if it["status"] == "past" else ""}"><div class="when">{html.escape(when)}'
            f'<small><span class="badge {it["status"]}">{badge}</span></small></div>'
            f'<div class="what"><b>{html.escape(it["title"])}</b>{est}<p>{html.escape(it["detail"])}</p>'
            f'<details><summary>Rule: USCIS Policy Manual, page {it["page"]}</summary>'
            f'<blockquote>“{html.escape(it["quote"])}”<br><small>{html.escape(it["section"])}</small></blockquote>'
            f'</details></div></div>')
    sub = f"Program ends {fmt_day(inputs['program_end'])}" + (" · STEM extension" if inputs.get("stem") else "")
    st.html(f'<div class="tl"><h3>Your OPT dates</h3><div class="sub">{html.escape(sub)} · worked out from the '
            f'manual\'s rules, not by AI. Confirm with your DSO before you file.</div>{"".join(rows)}</div>')


def show_answer(entry: dict, key: str) -> None:
    with st.container(key=f"answer-{key}"):
        if entry.get("idk"):
            st.html('<div class="notfound"><b>Not found in the documents</b>The documents don\'t cover this. '
                    'Try different wording (official terms often help), or ask a narrower question.</div>')
            related = re.sub(r"^\s*I don'?t know based on the provided documents\.?\s*", "", entry.get("answer", ""),
                             flags=re.I)
            if related and related != entry.get("answer"):  # the model added related rules after declining
                st.markdown(with_chips(related, len(entry["sources"]), key), unsafe_allow_html=True)
            if entry.get("web"):
                show_web(entry, key)
            elif entry.get("can_web") and health.get("web_search"):
                if st.button("Search official websites", icon=":material/travel_explore:", key=f"web-{key}",
                             help="Searches uscis.gov, state.gov and other official U.S. government sites"):
                    with st.spinner("Searching official websites…"):
                        r = api("POST", "/ask/web", json={"question": entry["question"]})
                    entry["web"] = r.json() if r.status_code == 200 else {"error": error_text(r)}
                    st.rerun()
        else:
            unsupported = (entry.get("verification") or {}).get("unsupported") or []
            st.markdown(with_chips(entry["answer"], len(entry["sources"]), key, unsupported), unsafe_allow_html=True)
        if check_lines(entry):
            st.html(check_lines(entry))
        if entry.get("truncated"):
            st.html('<div class="cutoff">This answer was cut short. Ask a narrower question to get the rest.</div>')
        if st.session_state.get("show_details", False) and entry.get("meta"):
            st.html(f'<div class="meta">{html.escape(" · ".join(entry["meta"]))}</div>')
        cited = {c["number"] for c in entry.get("citations", [])}
        shown = [s for s in entry["sources"] if s["number"] in cited]
        rest = [s for s in entry["sources"] if s["number"] not in cited]
        if shown and st.session_state.get("show_sources", True):
            cards = "".join(source_card(s, key, entry["answer"]) for s in shown)
            more = ""
            if rest:
                more = (f'<details class="more"><summary>+ {len(rest)} more passage{"s" if len(rest) > 1 else ""} '
                        f'read</summary>{"".join(source_card(s, key, entry["answer"]) for s in rest)}</details>')
            st.html(f'<div class="srclabel">Sources</div>{cards}{more}')


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.html(CSS)
for k, v in {"history": [], "show_sources": True, "show_details": False, "scope": []}.items():
    st.session_state.setdefault(k, v)

try:
    status = load_status(st.session_state.visitor_session)
except Exception as e:  # API down: say so plainly and stop
    st.html('<div class="hero"><h1>DocuMind is starting up</h1><p>The answer service isn\'t reachable yet. '
            'If you just started it, wait a few seconds and refresh.</p></div>')
    st.caption(f"{API_URL} · {e}")
    st.stop()

health, docs, providers = status["health"], status["docs"], status["providers"]
private_mode = bool(health.get("uploads_private"))
limits = health.get("private_uploads") or {}
shared_docs = [d for d in docs if not d.get("private")]  # the site's library, not this visitor's uploads
configured = [p for p in providers if p["configured"]]
doc_by_id = {d["id"]: d for d in docs}
st.session_state.scope = [i for i in st.session_state.scope if i in doc_by_id]  # forget deleted documents
scoped = [doc_by_id[i] for i in st.session_state.scope]
scope_name = (short_title(scoped[0]["title"]) if len(scoped) == 1 else f"{len(scoped)} documents") if scoped else ""
is_uscis = any("uscis" in (d["title"] + d["source"]).lower() for d in shared_docs)
corpus = scope_name or ("the USCIS Policy Manual" if is_uscis and len(shared_docs) == 1
                        else ("your documents" if docs else ""))

# Top bar: brand on the left, actions on the right
with st.container(key="topbar"):
    left, right = st.columns([1, 2.2], vertical_alignment="center")
    left.html('<div class="brand"><div class="logo">D</div><div><div class="name">DocuMind</div>'
              '<div class="tag">Answers with sources</div></div></div>')
    actions = right.container(horizontal=True, horizontal_alignment="right", gap="small")
    if actions.button("New chat", icon=":material/add:", width="content"):
        st.session_state.history = []
        st.rerun()
    with actions.popover("Settings", icon=":material/tune:", width="content"):
        names = ([p["name"] for p in configured] or ["(none)"]) + (["auto"] if health.get("auto") else [])
        labels = {"anthropic": "Claude", "openai": "OpenAI", "ollama": "Ollama (local, free)", "groq": "Groq (free)",
                  "auto": "Auto: free model, Claude if the check fails", "(none)": "No model set up"}
        st.selectbox("Model", names, key="provider", format_func=lambda n: labels.get(n, n),
                     index=names.index("anthropic") if "anthropic" in names else 0)
        default_model = next((p["default_model"] for p in providers if p["name"] == st.session_state.provider), "")
        st.text_input("Model name", key="model", placeholder=default_model, help="Leave empty for the default")
        st.segmented_control("Search", ["hybrid", "vector", "keyword"], key="mode", default="hybrid",
                             help="Hybrid combines meaning-based and keyword search")
        if any(p["name"] == "anthropic" for p in configured):
            st.toggle("Check answers against sources", key="verify", value=bool(health.get("verify_default")),
                      help="A second, fast model checks every sentence against the passages it cites")
        st.toggle("Rerank results", key="rerank", value=False)
        st.slider("Passages given to the model", 1, 10, 5, key="top_k")
        st.toggle("Show sources", key="show_sources")
        st.toggle("Show cost and speed", key="show_details")
    if is_uscis:
        with actions.popover("OPT dates", icon=":material/event:", width="content"):
            st.markdown("**Your OPT, STEM OPT and cap-gap dates**")
            st.caption("Calculated from the manual's rules, each one quoted. Nothing you type here is stored.")
            with st.form("timeline_form", border=False):
                program_end = st.date_input("Program end date (on your I-20)", value=None, format="MM/DD/YYYY")
                opt_start = st.date_input("OPT start date (optional)", value=None, format="MM/DD/YYYY")
                opt_end = st.date_input("OPT end date on your EAD (optional)", value=None, format="MM/DD/YYYY")
                stem = st.checkbox("I plan to apply for the 24-month STEM extension")
                h1b = st.number_input("H-1B cap petition start year (optional)", min_value=0, max_value=2100,
                                      value=0, help="The year of the October 1 start date on your employer's petition")
                if st.form_submit_button("Show my dates", type="primary", use_container_width=True):
                    if not program_end:
                        st.warning("Enter your program end date.")
                    else:
                        body = {"program_end": program_end.isoformat(), "stem": stem,
                                "opt_start": opt_start.isoformat() if opt_start else None,
                                "opt_end": opt_end.isoformat() if opt_end else None,
                                "h1b_start_year": int(h1b) or None}
                        r = api("POST", "/timeline", json=body)
                        if r.status_code == 200:
                            st.session_state.timeline = (r.json(), body)
                            st.rerun()
                        else:
                            st.error(error_text(r))
    with actions.popover("Library", icon=":material/library_books:", width="content"):
        n_passages = sum(d["chunks"] for d in shared_docs)
        st.markdown(f"**{len(shared_docs)} document{'s' if len(shared_docs) != 1 else ''}** · {n_passages:,} passages")
        if docs:
            options = [0] + [d["id"] for d in docs]
            current = st.session_state.scope[0] if len(st.session_state.scope) == 1 else 0

            def doc_label(i: int) -> str:
                if i == 0:
                    return "All documents"
                d = doc_by_id[i]
                return f"🔒 {d['source']} (yours)" if d.get("private") else short_title(d["title"])
            choice = st.selectbox("Ask about", options, index=options.index(current), format_func=doc_label)
            if choice != current:
                st.session_state.scope = [] if choice == 0 else [choice]
                st.session_state.history = []
                st.rerun()
            can_remove = current and health.get("uploads_enabled", True) and (
                not private_mode or doc_by_id[current].get("private"))  # visitors remove only their own files
            if can_remove:
                if st.button("Remove" if private_mode else "Remove from library", icon=":material/delete:",
                             use_container_width=True):
                    api("DELETE", f"/documents/{current}")
                    st.session_state.scope, st.session_state.history = [], []
                    load_status.clear()
                    st.rerun()
        if health.get("uploads_enabled", True):
            if private_mode:
                st.markdown("**Ask about your own document**")
                st.caption(f"🔒 Private to you: nobody else can see or search it. Up to {limits.get('max_files', 3)} "
                           f"files, {limits.get('max_mb', 5)} MB and about {limits.get('max_pages', 60)} pages each. "
                           f"Deleted after {limits.get('ttl_hours', 6):g} hours; refreshing the page starts over.")
            uploads = st.file_uploader("Add documents", type=["pdf", "md", "txt", "html", "htm"],
                                       accept_multiple_files=True, label_visibility="collapsed",
                                       key=f"uploader-{st.session_state.get('uploads_done', 0)}")
            if uploads and st.button("Upload privately" if private_mode else "Add to library", type="primary",
                                     use_container_width=True):
                with st.spinner("Reading and indexing…"):
                    r = api("POST", "/documents", files=[("files", (f.name, f.getvalue())) for f in uploads])
                if r.status_code == 200:
                    added = []
                    for res in r.json():
                        if res["status"] == "failed":
                            st.warning(f"{res['file']}: {res['error']}")
                        else:
                            added.append(res["document_id"])
                            st.toast(f"{res['file']}: {res['status']} ({res['chunks']} passages)")
                    load_status.clear()
                    if added:  # questions now go to what was just uploaded
                        st.session_state.uploads_done = st.session_state.get("uploads_done", 0) + 1  # empty the box
                        st.session_state.scope = added
                        st.session_state.history = []
                        st.rerun()
                else:
                    try:  # per-file reasons (too long, too many files…) when every file was refused
                        for res in r.json()["detail"]["results"]:
                            st.warning(f"{res['file']}: {res['error']}")
                    except (ValueError, KeyError, TypeError):
                        st.error(error_text(r))
        else:
            st.caption("Adding documents is turned off on this site.")

# "Asking about" chip, with a way back to searching everything
if scoped:
    with st.container(key="scopebar", horizontal=True, vertical_alignment="center", gap="small"):
        st.html(f'<span class="scope">Asking about <b>{html.escape(scope_name)}</b></span>')
        if st.button("Search all documents", icon=":material/close:"):
            st.session_state.scope = []
            st.rerun()

# The chat box is pinned to the bottom wherever it's created; read it first so a new question
# hides the welcome screen right away.
typed = st.chat_input(f"Ask about {corpus}…" if corpus else "Ask a question…", disabled=not configured)
question = typed or st.session_state.pop("pending", None)

# The student's OPT timeline, when they've asked for it
if st.session_state.get("timeline"):
    items, inputs = st.session_state.timeline
    show_timeline(items, inputs)
    if st.button("Close dates", icon=":material/close:", key="close_timeline"):
        del st.session_state.timeline
        st.rerun()

# Empty state
if not st.session_state.history and not question and not st.session_state.get("timeline"):
    title = (f"Ask about {scope_name}" if scoped else
             "Ask the USCIS Policy Manual" if corpus == "the USCIS Policy Manual" else "Ask your documents")
    if scoped:
        n = sum(d["chunks"] for d in scoped)
        pill = f'<span class="pill"><span class="dot"></span>{n:,} passage{"s" if n != 1 else ""} · ready</span>'
    else:
        n_shared = sum(d["chunks"] for d in shared_docs)
        pill = (f'<span class="pill"><span class="dot"></span>{n_shared:,} passages from '
                f'{len(shared_docs)} document{"s" if len(shared_docs) != 1 else ""}</span>') if shared_docs else ""
    st.html(f'<div class="hero"><h1>{title}</h1><p>Clear answers that show the exact section and page they come '
            f'from.</p>{pill}</div>')
    if not docs:
        st.info("No documents yet. Open **Library** to add some.")
    elif not configured:
        st.warning("No answer model is set up. Add an API key to `.env`, or enable Ollama.")
    elif scoped or is_uscis:
        with st.container(key="suggest"):
            cols = st.columns(2)
            for i, q in enumerate(DOC_SUGGESTIONS if scoped else USCIS_SUGGESTIONS):
                if cols[i % 2].button(q, key=f"sugg-{i}", use_container_width=True):
                    st.session_state.pending = q
                    st.rerun()

# Conversation so far
for i, entry in enumerate(st.session_state.history):
    st.html(f'<div class="q">{html.escape(entry["question"])}</div>')
    show_answer(entry, key=str(i))

if question:
    st.html(f'<div class="q">{html.escape(question)}</div>')
    state: dict = {"sources": [], "done": {}, "error": None}
    body = {"question": question, "provider": st.session_state.get("provider"), "model": st.session_state.get("model") or None,
            "mode": st.session_state.get("mode") or "hybrid", "rerank": st.session_state.get("rerank", False),
            "top_k": st.session_state.get("top_k", 5), "stream": True,
            "document_ids": st.session_state.scope or None, "verify": st.session_state.get("verify")}
    status_box = st.empty()
    status_box.html('<div class="typing"><i></i><i></i><i></i>&nbsp;Searching the documents</div>')
    raw: list[str] = []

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
                    n = len(event["sources"])
                    status_box.html(f'<div class="typing"><i></i><i></i><i></i>&nbsp;Read {n} passage'
                                    f'{"s" if n != 1 else ""} · writing the answer'
                                    f'{" and checking it" if body["provider"] == "auto" else ""}</div>')
                elif event["type"] == "delta":
                    if not raw:
                        status_box.empty()
                    raw.append(event["delta"])
                    yield event["delta"]
                elif event["type"] == "done":
                    state["done"] = event
                elif event["type"] == "error":
                    state["error"] = event["error"]["message"]

    live = st.empty()
    with live.container(key="answer-live"):
        st.write_stream(hide_markers(deltas()))
    status_box.empty()
    live.empty()
    if state["error"]:
        st.error(state["error"])
    else:
        done = state["done"]
        usage, latency = done.get("usage", {}), done.get("latency", {})
        cost = usage.get("cost_usd")
        used = done.get("provider") or body["provider"]
        meta = [{"anthropic": "Claude", "openai": "OpenAI", "ollama": "Ollama", "groq": "Groq"}.get(used, str(used)),
                f"{latency.get('total_ms', 0) / 1000:.1f} s",
                "free" if cost == 0 else (f"${cost:.4f}" if cost is not None else "cost unknown"),
                f"{(usage.get('input_tokens') or 0) + (usage.get('output_tokens') or 0):,} tokens"]
        entry = {"question": question, "answer": "".join(raw), "sources": state["sources"],
                 "citations": done.get("citations", []), "idk": done.get("idk", False),
                 "truncated": done.get("truncated", False), "meta": meta,
                 "verification": done.get("verification"), "route": done.get("route"),
                 # web search only for the shared library, never for a visitor's own (private) files
                 "can_web": not any(d.get("private") for d in scoped)}
        st.session_state.history.append(entry)
        show_answer(entry, key=str(len(st.session_state.history) - 1))

st.html('<div class="disclaimer">DocuMind can make mistakes and isn\'t legal advice. '
        'Check the cited source, or a qualified professional, before acting on an answer.</div>')
