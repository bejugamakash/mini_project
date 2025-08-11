import os
import json
import hashlib
import asyncio
from dataclasses import dataclass, field
from typing import List, Optional

from PyPDF2 import PdfReader
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph

# === New Imports for Vector DB ===
from langchain.text_splitter import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema.document import Document

# === New Import for Mind Map Tool ===
from langchain_core.tools import tool

# === Load API Key ===
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# === Ensure event loop exists for Streamlit compatibility ===
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# === Vector DB & Embedding Setup ===
embedding = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

CHROMA_DIR = "chroma_db"
os.makedirs(CHROMA_DIR, exist_ok=True)

vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embedding
)

def compute_checksum(text):
    return hashlib.md5(text.encode()).hexdigest()

def add_document_to_vectorstore(doc_text, source="user_upload"):
    chunks = CharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_text(doc_text)
    docs = [Document(page_content=chunk, metadata={"source": source, "checksum": compute_checksum(chunk)}) for chunk in chunks]
    vectorstore.add_documents(docs)

def search_similar_context(query, k=3):
    return vectorstore.similarity_search(query, k=k)

# === PDF Loader ===
def load_pdf_text(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# === Agent State ===
@dataclass
class AgentState:
    user_input: Optional[str] = None
    document_text: Optional[str] = None
    messages: List = field(default_factory=list)
    starred_answers: List[str] = field(default_factory=list)
    recent_context: str = ""

    def _getitem_(self, key):
        if not isinstance(key, str):
            raise TypeError(f"Key must be a string, got {type(key).__name__}")
        return getattr(self, key, None)

    def _setitem_(self, key, value):
        if not isinstance(key, str):
            raise TypeError(f"Key must be a string, got {type(key).__name__}")
        setattr(self, key, value)

    def _contains_(self, key):
        return isinstance(key, str) and hasattr(self, key)

# === Mind Map Tool (Updated for Reliability) ===
@tool
def mindmap_tool_v1(text: str) -> dict:
    """
    Generate a hierarchical mind map structure from a document's text.
    Returns a dictionary with Main Topic and Subtopics.
    """
    prompt = f"""
    Analyze the text and create a structured mind map of topics and subtopics.
    Return valid JSON format only:
    {{
        "Main Topic": "Topic Name",
        "Subtopics": [
            {{"Title": "Subtopic 1", "Details": ["Point 1", "Point 2"]}},
            {{"Title": "Subtopic 2", "Details": ["Point 1", "Point 2"]}}
        ]
    }}
    Text: {text}
    """
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)

    try:
        import re
        raw_text = response.text.strip()
        json_like = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if json_like:
            return json.loads(json_like.group())
        else:
            return {"Main Topic": "Unknown", "Subtopics": []}
    except Exception as e:
        print("Error parsing mind map:", e)
        return {"Main Topic": "Unknown", "Subtopics": []}

# === Chat with Vector Cache ===
def call_gemini(state: AgentState):
    prompt = state.user_input or ""
    similar_docs = search_similar_context(prompt)
    context = "\n\n".join([doc.page_content for doc in similar_docs]) if similar_docs else ""

    full_prompt = f"{context}\n\n{prompt}" if context else prompt
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(full_prompt)
    reply = response.text

    # Save chat history locally
    history = {
        "user": prompt,
        "ai": reply
    }
    with open("chat_history.json", "a", encoding="utf-8") as f:
        f.write(json.dumps(history) + "\n")

    state.recent_context = reply
    state.messages.append(HumanMessage(content=prompt))
    state.messages.append(AIMessage(content=reply))
    return state

# === Study Agent Builder ===
def build_study_agent():
    workflow = StateGraph(AgentState)
    workflow.add_node("ChatNode", RunnableLambda(call_gemini))
    workflow.set_entry_point("ChatNode")
    return workflow.compile()

study_agent_app = build_study_agent()

# === Quiz Generator ===
def generate_quiz_from_text(text):
    prompt = f"""
    Create 5 MCQ questions from the text below.
    Format it like:
    {{
      "questions": [
        {{
          "question": "What is photosynthesis?",
          "options": ["Option A", "Option B", "Option C", "Option D"],
          "answer": "Option B"
        }},
        ...
      ]
    }}

    TEXT:
    {text}
    """
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)

    try:
        import re
        raw_text = response.text.strip()
        json_like = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if json_like:
            return json.loads(json_like.group())
        else:
            return {"questions": []}
    except Exception as e:
        print("Error parsing quiz:", e)
        return {"questions": []}

# === LangGraph Tools ===
def quiz_tool():
    return RunnableLambda(lambda input: generate_quiz_from_text(input["input"]))


from langchain_core.runnables import RunnableLambda

def summary_tool():
    def summarize(input):
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"Summarize the following content:\n{input['input']}"
        response = model.generate_content(prompt)
        return response.text
    return RunnableLambda(summarize)



def chat_tool():
    def answer(input):
        similar_docs = search_similar_context(input["input"])
        context = "\n\n".join([doc.page_content for doc in similar_docs]) if similar_docs else ""
        prompt = f"{context}\n\n{input['input']}" if context else input["input"]

        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    return RunnableLambda(answer)

# === Mindmap Tool (Runnable version) ===
from langchain_core.runnables import RunnableLambda

def extract_mindmap_concepts(text):
    prompt = f"""
    Extract key topics and subtopics from the following text in a nested bullet point format:
    \"\"\"
    {text}
    \"\"\"
    """
    response = genai.GenerativeModel("gemini-pro").generate_content(prompt)
    return response.text.strip()

mindmap_tool = RunnableLambda(lambda x: {"mindmap": extract_mindmap_concepts(x["text"])})

# === Starred Answer Saver ===
def save_starred_answer(answer):
    with open("starred_answers.json", "a", encoding="utf-8") as f:
        f.write(json.dumps({"starred": answer}) + "\n")

# === Simple run_agent for direct Q&A ===
def run_agent(user_input):
    similar_docs = search_similar_context(user_input)
    context = "\n\n".join([doc.page_content for doc in similar_docs]) if similar_docs else ""
    full_prompt = f"{context}\n\n{user_input}" if context else user_input

    model = genai.GenerativeModel("gemini-2.5-flash")
    chat = model.start_chat(history=[])
    response = chat.send_message(full_prompt)
    return response.text






