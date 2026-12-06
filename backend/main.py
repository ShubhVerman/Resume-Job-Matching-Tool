import re
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

from fastapi import FastAPI, File, Form, UploadFile
from backend.schemas import MatchRequest, MatchResponse 
from backend.files import validate_file 
from backend.parser import extract_text

app = FastAPI(title="Resume-Job Matching API", version="0.1.0")

def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9+#]+", text.lower())
    return set(words) - STOPWORDS


@app.get ( "/")
def root ():
    return {"message": "Resume-Job Matching API is running"}

@app.get("/health")
def health ():
    return {"status": "healthy"}

@app.get("/about")
def about():
    return {
        "project": "Resume-Job Matching Tool",
        "version": "0.1.0",
        "author": "Shubh Verma",
    }

@app.get("/hello/{name}")
def hello(name: str):
    return {"greeting": f"Hello, {name}!"}

def compute_match(resume_text: str, jd_text: str) -> MatchResponse:
    resume_words = tokenize(resume_text)
    jd_words = tokenize(jd_text)

    matched = resume_words & jd_words
    missing = jd_words - resume_words

    score = len(matched) / len(jd_words) if jd_words else 0.0

    return MatchResponse(
        match_score=round(score, 3),
        matched_words=sorted(matched),
        missing_words=sorted(missing),
    )


@app.post("/match", response_model=MatchResponse)
def match(request: MatchRequest):
    return compute_match(request.resume_text, request.job_description)

@app.post("/match-file", response_model=MatchResponse)
async def match_file(
    resume: UploadFile = File(...),
    job_description: str = Form(..., min_length=20),
):
    data = await resume.read()
    file_type = validate_file(data)
    resume_text = extract_text(data, file_type)
    return compute_match(resume_text, job_description)

@app.post("/extract-text")
async def extract_text_preview(resume: UploadFile = File(...)):
    data = await resume.read()
    file_type = validate_file(data)
    text = extract_text(data, file_type)
    return {
        "file_type": file_type,
        "characters": len(text),
        "preview": text[:300],
    }