from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableLambda
from dataclasses import dataclass, field
from typing import List, Optional
import os
import google.generativeai as genai
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from pymongo import MongoClient
import datetime

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# MongoDB Setup
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URI)
db = client["studynest"]
chat_collection = db["chat_history"]

@dataclass
class AgentState:
    messages: List = field(default_factory=list)
    document_text: Optional[str] = None

def load_pdf_text(file_path):
    reader = PdfReader(file_path)
    return "".join([p.extract_text() or "" for p in reader.pages])

def call_gemini(state: AgentState):
    model = genai.GenerativeModel("gemini-2.5-flash")
    context = "\n".join([msg.content for msg in state.messages if hasattr(msg, "content")])

    if state.document_text:
        context = f"Document:\n{state.document_text}\n\nUser:\n{context}"
    context = context[-8000:]

    try:
        response = model.generate_content([context])
        response_text = response.text
    except Exception as e:
        response_text = f"⚠️ Gemini API Error: {str(e)}"

    # Save to MongoDB
    chat_collection.insert_one({
        "timestamp": datetime.datetime.utcnow(),
        "prompt": context,
        "response": response_text
    })

    return {"messages": [AIMessage(content=response_text)]}

workflow = StateGraph(AgentState)
workflow.add_node("chat", RunnableLambda(call_gemini))
workflow.set_entry_point("chat")
workflow.set_finish_point("chat")

study_agent_app = workflow.compile()
