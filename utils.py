import os
import json
import csv
import time
import pickle
import hashlib
from datetime import datetime
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import google.generativeai as genai
from pymongo import MongoClient
from agent_graph import run_agent

# === Load API and Mongo credentials ===
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")

# === MongoDB setup ===
client = MongoClient(MONGO_URI)
db = client["studynest"]
chat_collection = db["chat_history"]

# === Extract Text from Uploaded PDF ===
def extract_text_from_uploaded_pdf(uploaded_file):
    uploaded_file.seek(0)
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def extract_pdf_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# === Gemini Response Generator ===
def gemini_generate(prompt: str) -> str:
    if not GEMINI_API_KEY:
        return "Gemini API key not found. Please set GEMINI_API_KEY in your .env file."
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error with Gemini API: {e}"

# === Session Timer Utilities ===
def start_timer():
    return time.time()

def get_session_duration(start_time):
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    return f"{minutes}m {seconds}s"

def compute_session_time(start_time):
    return round((time.time() - start_time) / 60, 2)

# === Starred Answers Save/Load ===
def save_starred_answer(answer, filename="starred_answers.json"):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)
    existing = []

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    if isinstance(answer, dict) and "question" in answer and "answer" in answer:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": answer["question"],
            "answer": answer["answer"]
        }
    else:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "starred": answer
        }

    existing.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

def get_starred_answers(filename="starred_answers.json"):
    path = os.path.join("data", filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

# === Quiz Score Save/Load ===
def save_quiz_score(score_entry, filename="quiz_scores.pkl"):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)

    if os.path.exists(path):
        with open(path, "rb") as f:
            scores = pickle.load(f)
    else:
        scores = []

    scores.append(score_entry)

    with open(path, "wb") as f:
        pickle.dump(scores, f)

def load_quiz_scores(filename="quiz_scores.pkl"):
    path = os.path.join("data", filename)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return []

# === Export Utilities ===
def export_to_file(data, filename, filetype="json"):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)

    if filetype == "json":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    elif filetype == "csv":
        if not data:
            return
        keys = data[0].keys()
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(data)

def export_chat_to_csv(messages):
    with open("chat_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Role", "Message"])
        for msg in messages:
            writer.writerow([msg["role"], msg["content"]])

def export_quiz_to_csv(responses):
    with open("quiz_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Question", "Selected Answer", "Correct Answer"])
        for row in responses:
            writer.writerow([row["question"], row["selected"], row["correct"]])

# === Chat History Save/Load ===
def save_chat_message(question, answer):
    history = get_local_chat_history()
    history.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "question": question,
        "answer": answer
    })
    with open("chat_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

def get_local_chat_history():
    if not os.path.exists("chat_history.json"):
        return []
    with open("chat_history.json", "r", encoding="utf-8") as f:
        return json.load(f)

def get_chat_history(limit=10):
    chats = chat_collection.find().sort("timestamp", -1).limit(limit)
    return list(chats)

def save_chat_history(chat_history, folder="chat_history"):
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = os.path.join(folder, f"chat_{timestamp}.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(chat_history, f, ensure_ascii=False, indent=4)

# === Get Quiz Scores from JSON files ===
def get_quiz_scores(folder="quiz_scores"):
    scores = []
    if not os.path.exists(folder):
        return scores
    for file in os.listdir(folder):
        if file.endswith(".json"):
            with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    scores.append(data)
                except json.JSONDecodeError:
                    continue
    return scores

# === Fallback Quiz Generator ===
def generate_quiz(text, num_questions=5):
    questions = []
    for i in range(1, num_questions + 1):
        questions.append({
            "question": f"Sample Question {i} based on text",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "answer": "Option A"
        })
    return questions

# === Cache Wrapper ===
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def cache_or_gemini(input_text):
    cache_key = hashlib.md5(input_text.encode()).hexdigest()
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.json")

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            response = json.load(f)
    else:
        response = run_agent(input_text)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(response, f, ensure_ascii=False, indent=2)

    return response

    return questions

