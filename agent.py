import os
import google.generativeai as genai
from langchain.llms import OpenAI
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from utils import gemini_generate

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

llm = OpenAI(openai_api_key=OPENAI_API_KEY, temperature=0.2)
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

# Vector store setup (ChromaDB)
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# Memory for conversation
memory = []

# --- Gemini Example: Generate a response using Gemini ---
load_dotenv()
GEMINI_API_KEY = os.getenv("AIzaSyAWk9m_IJ4s_RmnDHIiqn3nbf6a9oYefdc")

def gemini_generate(prompt: str) -> str:
    """Generate a response using Google's Gemini model."""
    if not GEMINI_API_KEY:
        return "Gemini API key not found. Please set GEMINI_API_KEY in your .env file."
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error with Gemini API: {e}"

# --- Existing OpenAI/LangChain code below ---

def process_pdf(pdf_path: str):
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)
    vectorstore.add_texts(chunks)
    return text, chunks

def summarize_text(text: str) -> str:
    prompt = PromptTemplate(
        input_variables=["text"],
        template="""Summarize the following study material in a concise way for students:\n\n{text}\n\nSummary:"""
    )
    return llm(prompt.format(text=text))

def generate_questions(text: str) -> str:
    prompt = PromptTemplate(
        input_variables=["text"],
        template="""Generate a mix of MCQs, short answer, and long answer questions from the following text:\n\n{text}\n\nQuestions:"""
    )
    return llm(prompt.format(text=text))

def answer_question(question: str) -> str:
    chain = ConversationalRetrievalChain.from_llm(llm, vectorstore.as_retriever())
    result = chain({"question": question, "chat_history": memory})
    memory.append((question, result["answer"]))
    return result["answer"]

def generate_study_plan(text: str) -> str:
    prompt = PromptTemplate(
        input_variables=["text"],
        template="""Based on the following material, create a weekly study plan for a student preparing for exams.\n\n{text}\n\nStudy Plan:"""
    )
    return llm(prompt.format(text=text)) 