import re
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

from fastapi import FastAPI, File, UploadFile
from backend.schemas import MatchRequest, MatchResponse 
from backend.files import validate_file 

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

@app.post("/match", response_model=MatchResponse)
def match(request: MatchRequest):
    resume_words = tokenize(request.resume_text)   
    jd_words = tokenize(request.job_description)  

    matched = resume_words & jd_words
    missing = jd_words - resume_words

    score = len(matched) / len(jd_words) if jd_words else 0.0

    return MatchResponse(
        match_score=round(score, 3),
        matched_words=sorted(matched),
        missing_words=sorted(missing),
    )

@app.post("/upload-test")
async def upload_test(resume: UploadFile = File(...)):
    data = await resume.read()
    file_type = validate_file(data)
    return {
        "filename": resume.filename,
        "detected_type": file_type,
        "size_kb": round(len(data) / 1024, 1),
    }