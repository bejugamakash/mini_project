import streamlit as st
from PyPDF2 import PdfReader
from agent_graph import run_agent, quiz_tool, summary_tool, generate_quiz_from_text, mindmap_tool
import random
import time
import pandas as pd
from datetime import datetime
import hashlib

# ----------------- Session State Init -----------------
def init_state():
    defaults = {
        "chat_history": [],
        "user_input": "",
        "selected_pdf_text": "",
        "saved_answers": [],
        "quiz_questions": [],
        "quiz_submitted": False,
        "user_answers": {},
        "quiz_scores": [],
        "start_time": time.time(),
        "recent_topics": [],
        "study_tips": "",
        "last_pdf_hash": None,
        "quiz_data": None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

# ----------------- UI Config -----------------
st.set_page_config(page_title="StudyNest", layout="wide")
st.title("🧠 StudyNest - Your AI Study Companion")

# ----------------- Sidebar Navigation -----------------
page = st.sidebar.radio("📚 Navigate", ["Chat", "Quiz", "Dashboard", "Mind Map"])

# ----------------- PDF Text Extractor -----------------
def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# ----------------- Chat -----------------
if page == "Chat":
    st.subheader("💬 General Chat with AI")

    for msg in st.session_state.chat_history:
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])

    user_input = st.chat_input("Type your question...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.recent_topics.append(user_input)
        st.session_state.recent_topics = st.session_state.recent_topics[-3:]

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                ai_reply = run_agent(user_input)
            st.markdown(ai_reply)

        st.session_state.chat_history.append({"role": "ai", "content": ai_reply})

# ----------------- Quiz Generator -----------------
elif page == "Quiz":
    st.subheader("📘 Quiz Generator")
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"], key="quiz_pdf")

    def hash_file(file):
        return hashlib.md5(file.read()).hexdigest()

    if uploaded_pdf:
        uploaded_pdf.seek(0)
        new_hash = hash_file(uploaded_pdf)

        if new_hash != st.session_state.last_pdf_hash:
            st.session_state.last_pdf_hash = new_hash
            uploaded_pdf.seek(0)
            reader = PdfReader(uploaded_pdf)
            pdf_text = "\n".join([page.extract_text() or "" for page in reader.pages])
            st.session_state.quiz_data = generate_quiz_from_text(pdf_text)
            st.success("✅ New quiz generated from uploaded PDF!")
        else:
            st.info("📄 Same PDF detected. Showing previously generated quiz.")

        quiz_data = st.session_state.quiz_data

        if quiz_data and quiz_data.get("questions"):
            st.subheader("📝 Take the Quiz")

            for i, q in enumerate(quiz_data["questions"]):
                st.markdown(f"Q{i+1}: {q['question']}")

                with st.form(key=f"form_q{i}"):
                    selected = st.radio(
                        f"Select your answer for Q{i+1}",
                        q["options"],
                        key=f"radio_q{i}"
                    )
                    submitted = st.form_submit_button("Submit")

                    if submitted:
                        if selected == q["answer"]:
                            st.success("✅ Correct!")
                        else:
                            st.error(f"❌ Incorrect! Correct answer: {q['answer']}")
    else:
        st.info("📂 Please upload a PDF to begin.")

# ----------------- Dashboard -----------------
elif page == "Dashboard":
    st.subheader("📊 Dashboard Analytics")

    total_questions = sum(score['total'] for score in st.session_state.quiz_scores)
    total_correct = sum(score['score'] for score in st.session_state.quiz_scores)
    accuracy = (total_correct / total_questions * 100) if total_questions else 0

    st.metric("Total Questions", total_questions)
    st.metric("Correct Answers", total_correct)
    st.metric("Accuracy (%)", f"{accuracy:.2f}")

    if st.session_state.quiz_scores:
        df = pd.DataFrame(st.session_state.quiz_scores)
        st.line_chart(df.set_index("timestamp")["score"])

    elapsed_time = time.time() - st.session_state.start_time
    minutes, seconds = divmod(int(elapsed_time), 60)
    st.write(f"⏱ Session Time: {minutes}m {seconds}s")

    if st.session_state.recent_topics:
        st.markdown("### 🧠 Recent Topics Discussed")
        for topic in st.session_state.recent_topics[::-1]:
            st.write(f"• {topic}")

# ----------------- Mind Map -----------------
if page == "Mind Map":
    import mindmap
    mindmap.mindmap_ui()

