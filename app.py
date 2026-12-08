import json
import re
from datetime import date
from typing import Any

import streamlit as st
from groq import Groq
from tavily import TavilyClient

# ---------------------------- App configuration ----------------------------
st.set_page_config(
    page_title="PMS Punjab GK Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL = "openai/gpt-oss-120b"
TARGET_YEARS = ("2025", "2026")
DATA_FILE = "data/verified_facts.json"

st.title("📚 PMS Punjab GK Assistant")
st.caption("Punjab-focused exam preparation | Verified knowledge + live web research")

# ---------------------------- Secrets / clients -----------------------------
def get_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default)).strip()
    except Exception:
        return default

GROQ_API_KEY = get_secret("GROQ_API_KEY")
TAVILY_API_KEY = get_secret("TAVILY_API_KEY")

@st.cache_resource
def get_groq_client(api_key: str):
    return Groq(api_key=api_key)

@st.cache_resource
def get_tavily_client(api_key: str):
    return TavilyClient(api_key=api_key)

def load_verified_facts() -> list[dict]:
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, list) else payload.get("facts", [])
    except FileNotFoundError:
        return []
    except Exception as exc:
        st.warning(f"Could not read the verified-facts database: {exc}")
        return []

def fact_matches(fact: dict, query: str, subject: str = "All") -> bool:
    haystack = " ".join(str(fact.get(k, "")) for k in
                        ("subject", "topic", "question", "fact", "answer", "tags")).lower()
    terms = [t for t in re.findall(r"[\w-]+", query.lower()) if len(t) > 2]
    text_match = not terms or any(term in haystack for term in terms)
    subject_match = subject == "All" or str(fact.get("subject", "")).lower() in (
        subject.lower(), "general knowledge", "current affairs"
    )
    year = str(fact.get("year", ""))
    year_match = year in TARGET_YEARS or year == ""
    return text_match and subject_match and year_match

def search_web(query: str, max_results: int = 6) -> list[dict]:
    if not TAVILY_API_KEY:
        return []
    client = get_tavily_client(TAVILY_API_KEY)
    search_query = (
        f"{query} Pakistan Punjab 2025 OR 2026 "
        "official government report statistics notification"
    )
    try:
        response = client.search(
            query=search_query,
            topic="general",
            search_depth="advanced",
            max_results=max_results,
            include_answer=False,
            include_raw_content=False,
        )
        results = response.get("results", [])
        cleaned = []
        for item in results:
            url = item.get("url", "")
            if not url.startswith("http"):
                continue
            cleaned.append({
                "title": item.get("title", "Untitled source"),
                "url": url,
                "content": item.get("content", ""),
                "published_date": item.get("published_date") or "Date not provided",
                "score": item.get("score", 0),
            })
        return cleaned
    except Exception as exc:
        st.error(f"Web search failed: {exc}")
        return []

def format_database_context(facts: list[dict]) -> str:
    if not facts:
        return "No matching entries were found in the local verified-facts database."
    lines = []
    for item in facts[:12]:
        lines.append(
            f"Subject: {item.get('subject','')}; Topic: {item.get('topic','')}; "
            f"Year: {item.get('year','')}; Fact: {item.get('fact', item.get('question',''))}; "
            f"Answer: {item.get('answer','')}; Source: {item.get('source','')}"
        )
    return "\n".join(lines)

def format_web_context(results: list[dict]) -> str:
    if not results:
        return "No live web results were retrieved."
    return "\n\n".join(
        f"Title: {r['title']}\nPublished: {r['published_date']}\n"
        f"URL: {r['url']}\nExtract: {r['content'][:1800]}"
        for r in results
    )

def ask_groq(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Secrets.")
    client = get_groq_client(GROQ_API_KEY)
    kwargs: dict[str, Any] = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 3500,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""

def make_research_context(query: str, subject: str = "All"):
    db = [f for f in load_verified_facts() if fact_matches(f, query, subject)]
    web = search_web(query)
    return db, web

SYSTEM_RULES = """
You are a careful PMS Punjab General Knowledge tutor.
Use ONLY the supplied database and web-search extracts for factual claims about
recent events, statistics, office holders, laws, budgets, appointments, rankings,
and dates. Do not invent facts, figures, dates, citations, or source URLs.
If sources conflict or do not support an answer, say what is uncertain and what
needs verification. Clearly distinguish established historical background from
2025-2026 updates. Cite sources inline as [1], [2], matching the supplied source
list. Give the publication date when available. Prefer primary government and
institutional sources over news reports. Never claim that search results prove
something they do not say.
"""

# ---------------------------- Sidebar ---------------------------------------
with st.sidebar:
    st.header("Study settings")
    subject = st.selectbox(
        "Subject",
        ["All", "Pakistan Affairs", "Punjab GK", "Current Affairs",
         "General Science", "Geography", "Everyday Science", "Computer"],
    )
    st.info("Current-affairs coverage target: 2025–2026")
    st.caption(f"AI model: {MODEL}")
    st.caption("Live web search: " + ("Connected" if TAVILY_API_KEY else "Not configured"))
    st.caption("Local fact bank: " + ("Loaded" if load_verified_facts() else "Empty starter database"))

# ---------------------------- Main tabs -------------------------------------
tab_quiz, tab_papers, tab_ask, tab_sources = st.tabs(
    ["📝 Quiz", "📄 Past Papers", "💬 Ask Anything", "🔎 Research & Sources"]
)

with tab_quiz:
    st.subheader("Generate a topic-wise PMS quiz")
    c1, c2, c3 = st.columns(3)
    with c1:
        quiz_subject = st.selectbox(
            "Quiz subject",
            ["Punjab GK", "Pakistan Affairs", "Current Affairs", "General Science",
             "Geography", "Everyday Science", "Computer"],
            key="quiz_subject",
        )
    with c2:
        quiz_topic = st.text_input("Topic", "18th Amendment")
    with c3:
        count = st.selectbox("Number of MCQs", [5, 10, 15, 20], index=1)

    if st.button("Generate quiz", type="primary", key="generate_quiz"):
        if not quiz_topic.strip():
            st.warning("Enter a topic first.")
        else:
            with st.spinner("Searching sources and preparing your quiz..."):
                db, web = make_research_context(
                    f"{quiz_subject} {quiz_topic} important facts dates 2025 2026",
                    quiz_subject,
                )
                prompt = f"""
Create {count} exam-standard MCQs for PMS Punjab preparation.
Subject: {quiz_subject}
Topic: {quiz_topic}
Target recent coverage: 2025-2026, but include timeless/core concepts where useful.
Use the supplied material. Do not invent current facts. Every answer must be
supported by the context. If context is insufficient for a current fact, avoid
that question. Include a short explanation and source references.

DATABASE:
{format_database_context(db)}

LIVE SEARCH RESULTS:
{format_web_context(web)}

Return valid JSON only in this shape:
{{
 "questions": [
  {{
   "question": "Question text",
   "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
   "answer": "A",
   "explanation": "Brief explanation",
   "source_numbers": [1]
  }}
 ]
}}
"""
                try:
                    raw = ask_groq(
                        "You create accurate competitive-exam MCQs. Return valid JSON only.",
                        prompt,
                        json_mode=True,
                    )
                    data = json.loads(raw)
                    questions = data.get("questions", [])
                    if not questions:
                        st.warning("The model did not return questions. Try a narrower topic.")
                    else:
                        st.session_state["quiz_questions"] = questions
                        st.session_state["quiz_sources"] = web
                        st.session_state["quiz_topic"] = quiz_topic
                except Exception as exc:
                    st.error(f"Quiz generation failed: {exc}")

    questions = st.session_state.get("quiz_questions", [])
    if questions:
        st.markdown(f"### Quiz: {st.session_state.get('quiz_topic','')}")
        with st.form("quiz_answer_form"):
            answers = {}
            for i, q in enumerate(questions):
                st.markdown(f"**Q{i+1}. {q.get('question','')}**")
                options = q.get("options", [])
                answers[i] = st.radio(
                    f"Select an answer for Q{i+1}",
                    options,
                    index=None,
                    key=f"quiz_answer_{i}",
                    label_visibility="collapsed",
                )
            submitted = st.form_submit_button("Submit answers", type="primary")
        if submitted:
            score = 0
            for i, q in enumerate(questions):
                chosen = answers.get(i) or ""
                chosen_letter = chosen.strip()[:1].upper()
                correct = str(q.get("answer", "")).strip()[:1].upper()
                is_correct = chosen_letter == correct
                score += int(is_correct)
                st.markdown(f"**Q{i+1}: {'✅ Correct' if is_correct else '❌ Incorrect'}**")
                st.write(f"Correct answer: {q.get('answer','')}")
                st.write(q.get("explanation", ""))
            st.success(f"Your score: {score}/{len(questions)}")

        sources = st.session_state.get("quiz_sources", [])
        if sources:
            with st.expander("Sources used for this quiz"):
                for i, src in enumerate(sources, 1):
                    st.markdown(f"{i}. [{src['title']}]({src['url']}) — {src['published_date']}")

with tab_papers:
    st.subheader("Past-paper practice")
    st.write(
        "Add your own authentic PMS/PPSC past-paper questions to "
        "`data/past_papers.json`. The starter file explains the format."
    )
    try:
        with open("data/past_papers.json", "r", encoding="utf-8") as f:
            papers = json.load(f)
    except Exception:
        papers = []
    if papers:
        paper_subject = st.selectbox(
            "Past-paper subject",
            sorted(set(p.get("subject", "Other") for p in papers)),
        )
        filtered = [p for p in papers if p.get("subject") == paper_subject]
        for item in filtered:
            st.markdown(f"**{item.get('year','')} — {item.get('question','')}**")
            if item.get("answer"):
                with st.expander("View answer / explanation"):
                    st.write(item["answer"])
                    if item.get("source"):
                        st.markdown(f"Source: {item['source']}")
    else:
        st.info("No past-paper questions have been added yet. Use the JSON template in the data folder.")

with tab_ask:
    st.subheader("Ask a question")
    question = st.text_area(
        "Ask about Punjab GK, Pakistan Affairs, current affairs or another PMS topic",
        placeholder="Example: What were the major fiscal developments in Pakistan during 2025-26?",
        height=110,
    )
    ask_subject = st.selectbox(
        "Context category",
        ["All", "Punjab GK", "Pakistan Affairs", "Current Affairs", "Geography",
         "General Science", "Everyday Science", "Computer"],
        key="ask_subject",
    )
    if st.button("Research and answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Checking the fact bank and searching the web..."):
                db, web = make_research_context(question, ask_subject)
                prompt = f"""
Answer this PMS candidate's question clearly and in an exam-oriented structure.
Question: {question}
Context category: {ask_subject}
Pay special attention to developments in 2025-2026.
Use headings and concise bullet points. Include a short exam takeaway.
If no reliable evidence is supplied, say so instead of guessing.

VERIFIED LOCAL DATABASE:
{format_database_context(db)}

LIVE WEB SEARCH:
{format_web_context(web)}

At the end add a Sources list with numbered title, publication date if known,
and exact URL. Use only URLs supplied above.
"""
                try:
                    answer = ask_groq(SYSTEM_RULES, prompt)
                    st.session_state["last_answer"] = answer
                    st.session_state["last_sources"] = web
                except Exception as exc:
                    st.error(f"Could not generate an answer: {exc}")

    if st.session_state.get("last_answer"):
        st.markdown(st.session_state["last_answer"])
        sources = st.session_state.get("last_sources", [])
        if sources:
            st.markdown("#### Retrieved web sources")
            for i, src in enumerate(sources, 1):
                st.markdown(
                    f"{i}. [{src['title']}]({src['url']}) "
                    f"({src['published_date']})"
                )

with tab_sources:
    st.subheader("Research & source check")
    research_query = st.text_input(
        "Search a 2025–2026 topic",
        placeholder="Punjab budget 2025-26, Pakistan Economic Survey 2025-26...",
    )
    if st.button("Search sources", type="primary"):
        if not research_query.strip():
            st.warning("Enter a search query.")
        else:
            with st.spinner("Searching the web..."):
                results = search_web(research_query)
                st.session_state["research_results"] = results
    for i, result in enumerate(st.session_state.get("research_results", []), 1):
        st.markdown(f"**{i}. [{result['title']}]({result['url']})**")
        st.caption(f"Published: {result['published_date']} | Search relevance: {result['score']:.2f}")
        st.write(result["content"])
        st.divider()

st.divider()
st.caption(
    "Study aid only. Verify important laws, statistics, appointments and current "
    "office-holders against the original official document before memorising."
)
