import json
import os

import streamlit as st
from groq import Groq

# ---------------------------------------------------------------
# Config
# ---------------------------------------------------------------
st.set_page_config(page_title="PMS Punjab GK Assistant", page_icon="📘", layout="wide")

MODEL = "llama-3.3-70b-versatile"  # free-tier Groq model

SYSTEM = (
    "You are an expert tutor for the Punjab PMS (PPSC) competitive exam. "
    "Give accurate, exam-focused explanations with key facts, dates and short "
    "bullet points. If you are not sure of a fact, say so instead of guessing. "
    "Keep language simple and clear."
)

# Starter syllabus: EDIT this (or create data/syllabus.json) to match the
# official PPSC PMS syllabus exactly.
DEFAULT_SYLLABUS = {
    "Pakistan Affairs": [
        "Ideology of Pakistan",
        "Pakistan Movement",
        "Constitutional Development",
        "18th Amendment",
        "Foreign Policy of Pakistan",
        "Economy of Pakistan",
    ],
    "Current Affairs": [
        "National Current Affairs",
        "International Current Affairs",
        "CPEC",
        "Climate Change and Water Issues",
    ],
    "Islamic Studies": [
        "Seerah of the Holy Prophet (PBUH)",
        "Islamic Law and Jurisprudence",
        "Islamic Economic System",
        "Contemporary Issues",
    ],
    "Everyday Science": [
        "Physics in Daily Life",
        "Chemistry in Daily Life",
        "Biology and Health",
        "Environment and Ecology",
        "Information Technology",
    ],
    "Geography": [
        "Physical Geography",
        "Geography of Pakistan",
        "Rivers and Water Resources",
        "World Geography",
    ],
    "World History and Organizations": [
        "UN and Its Agencies",
        "OIC, SAARC, SCO",
        "Major World Events",
    ],
}


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
@st.cache_data
def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


@st.cache_resource
def get_client():
    key = st.secrets.get("GROQ_API_KEY", None) or os.environ.get("GROQ_API_KEY")
    if not key:
        st.error(
            "GROQ_API_KEY not found. Add it to .streamlit/secrets.toml "
            "(local) or the Secrets settings (Streamlit Cloud)."
        )
        st.stop()
    return Groq(api_key=key)


@st.cache_data(show_spinner=False)
def ask(prompt, temperature=0.3):
    r = get_client().chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return r.choices[0].message.content


def ask_uncached(prompt, temperature=0.6):
    r = get_client().chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return r.choices[0].message.content


syllabus = load_json("data/syllabus.json", DEFAULT_SYLLABUS)
papers = load_json("data/past_papers.json", [])

# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.title("📘 PMS Punjab GK Assistant")
st.caption("Study topics, practice quizzes, past papers and ask questions.")

with st.sidebar:
    st.header("About")
    st.write(
        "AI answers can contain mistakes. Always verify important facts, "
        "dates and figures from standard books and official sources."
    )
    if "score" in st.session_state:
        st.metric("Last quiz score", st.session_state.score)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📖 Study", "📝 Quiz", "📄 Past Papers", "💬 Ask Anything"]
)

# ---------------- Study ----------------
with tab1:
    c1, c2 = st.columns(2)
    subject = c1.selectbox("Subject", list(syllabus), key="study_subject")
    topic = c2.selectbox("Topic", syllabus[subject], key="study_topic")
    mode = st.radio(
        "Format",
        ["Full explanation", "Quick revision notes", "Important facts and dates"],
        horizontal=True,
    )
    if st.button("Explain", type="primary"):
        prompts = {
            "Full explanation": (
                f"Explain '{topic}' ({subject}) for PMS Punjab GK. Include: "
                "overview, key facts and dates, important terms, likely exam "
                "questions, and memory tips."
            ),
            "Quick revision notes": (
                f"Give concise bullet-point revision notes on '{topic}' "
                f"({subject}) for last-minute PMS preparation."
            ),
            "Important facts and dates": (
                f"List the most important facts, dates, names and figures "
                f"about '{topic}' ({subject}) that PMS exams commonly test."
            ),
        }
        with st.spinner("Preparing..."):
            st.markdown(ask(prompts[mode]))

# ---------------- Quiz ----------------
with tab2:
    c1, c2, c3 = st.columns([2, 2, 1])
    qs = c1.selectbox("Subject", list(syllabus), key="quiz_subject")
    qt = c2.selectbox("Topic", syllabus[qs], key="quiz_topic")
    n = c3.slider("Questions", 3, 10, 5)

    if st.button("Generate quiz", type="primary"):
        with st.spinner("Creating questions..."):
            raw = ask_uncached(
                f"Create {n} multiple-choice questions on '{qt}' ({qs}) for "
                "PMS Punjab GK. Return ONLY a JSON array, no other text, in "
                'this format: [{"q": "question", "options": ["opt1", "opt2", '
                '"opt3", "opt4"], "answer_index": 0, "explanation": "why"}]. '
                "answer_index is the 0-based index of the correct option."
            )
        try:
            data = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
            st.session_state.quiz = data
            st.session_state.quiz_id = st.session_state.get("quiz_id", 0) + 1
            st.session_state.pop("score", None)
        except Exception:
            st.error("Could not generate the quiz. Please try again.")

    quiz = st.session_state.get("quiz", [])
    if quiz:
        qid = st.session_state.quiz_id
        answers = {}
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['q']}**")
            answers[i] = st.radio(
                "Choose one",
                q["options"],
                index=None,
                key=f"q_{qid}_{i}",
                label_visibility="collapsed",
            )
        if st.button("Submit answers"):
            correct = 0
            for i, q in enumerate(quiz):
                right = q["options"][q["answer_index"]]
                if answers[i] == right:
                    correct += 1
                    st.success(f"Q{i + 1}: Correct")
                else:
                    st.error(f"Q{i + 1}: Wrong. Correct answer: {right}")
                st.caption(q.get("explanation", ""))
            st.session_state.score = f"{correct}/{len(quiz)}"
            st.info(f"Your score: {correct}/{len(quiz)}")

# ---------------- Past papers ----------------
with tab3:
    if papers:
        years = sorted({p["year"] for p in papers}, reverse=True)
        y = st.selectbox("Year", years)
        for idx, p in enumerate([p for p in papers if p["year"] == y]):
            with st.expander(f"{p['subject']}: {p['question'][:80]}"):
                st.write(p["question"])
                if p.get("answer_hint"):
                    st.caption(f"Hint: {p['answer_hint']}")
                if st.button("Model answer", key=f"pp_{y}_{idx}"):
                    with st.spinner("Writing answer..."):
                        st.markdown(
                            ask(f"Give a model exam answer for: {p['question']}")
                        )
    else:
        st.info(
            "No past papers loaded yet. Add them to data/past_papers.json "
            "(format below), or paste a question here to get a model answer."
        )
        st.code(
            '[{"year": 2023, "subject": "Pakistan Affairs", '
            '"question": "...", "answer_hint": "..."}]',
            language="json",
        )
        pq = st.text_area("Paste a past paper question")
        if st.button("Get model answer") and pq.strip():
            with st.spinner("Writing answer..."):
                st.markdown(ask(f"Give a model exam answer for: {pq}"))

# ---------------- Free chat ----------------
with tab4:
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for m in st.session_state.chat:
        st.chat_message(m["role"]).write(m["content"])
    if user_q := st.chat_input("Ask any PMS GK question"):
        st.session_state.chat.append({"role": "user", "content": user_q})
        st.chat_message("user").write(user_q)
        history = st.session_state.chat[-12:]  # keep context short
        r = get_client().chat.completions.create(
            model=MODEL,
            temperature=0.3,
            messages=[{"role": "system", "content": SYSTEM}] + history,
        )
        answer = r.choices[0].message.content
        st.session_state.chat.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").write(answer)
