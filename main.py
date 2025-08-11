import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from agent import process_pdf, summarize_text, generate_questions, answer_question, generate_study_plan

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PDF_STORAGE = "./uploaded_pdfs"
os.makedirs(PDF_STORAGE, exist_ok=True)

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(PDF_STORAGE, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())
    text, chunks = process_pdf(file_path)
    summary = summarize_text(text)
    questions = generate_questions(text)
    return {"summary": summary, "questions": questions, "filename": file.filename}

@app.post("/ask")
async def ask_question(question: str = Form(...)):
    answer = answer_question(question)
    return {"answer": answer}

@app.post("/study-plan")
async def study_plan(filename: str = Form(...)):
    file_path = os.path.join(PDF_STORAGE, filename)
    text, _ = process_pdf(file_path)
    plan = generate_study_plan(text)
    return {"plan": plan} 