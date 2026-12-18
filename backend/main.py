import re
import spacy
import logging
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

STOPWORDS = set(stopwords.words("english"))

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
WORD_PATTERN = re.compile(r"[a-z0-9][a-z0-9+#.]*")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from backend.schemas import MatchRequest, MatchResponse, TextRequest
from backend.files import validate_file 
from backend.parser import extract_text
from backend.embedder import EMBEDDER  
from backend.llm import LLMError, extract_job_requirements, extract_resume_profile
from backend.schemas import AnalysisResponse
from backend.scoring import analyze

logger = logging.getLogger(__name__)
app = FastAPI(title="Resume-Job Matching API", version="0.1.0")

def tokenize_list(text: str) -> list[str]:
    words = []
    for token in nlp(text):
        if token.text == "IT":
            words.append("it")
            continue

        lemma = token.lemma_.lower()
        if lemma in STOPWORDS or not WORD_PATTERN.fullmatch(lemma):
            continue

        words.append(lemma)
    return words


def tokenize(text: str) -> set[str]:
    return set(tokenize_list(text))

DATA_DIR = Path(__file__).parent.parent / "data"


def load_corpus(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


JOB_CORPUS = load_corpus(DATA_DIR / "job_corpus.txt")
CORPUS_TOKENS = [tokenize_list(jd) for jd in JOB_CORPUS]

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
        tfidf_score=round(tfidf_score(resume_text, jd_text), 3),
        embedding_score=round(embedding_score(resume_text, jd_text), 3),
        matched_words=sorted(matched),
        missing_words=sorted(missing),
    )

def tfidf_score(resume_text: str, jd_text: str) -> float:
    docs = CORPUS_TOKENS + [tokenize_list(resume_text), tokenize_list(jd_text)]
    vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens)
    vectors = vectorizer.fit_transform(docs)
    return float(cosine_similarity(vectors[-2], vectors[-1])[0][0])

def embedding_score(resume_text: str, jd_text: str) -> float:
    vectors = EMBEDDER.encode([resume_text, jd_text])
    return float(cosine_similarity([vectors[0]], [vectors[1]])[0][0])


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

@app.post("/lemmas")
def lemmas(request: TextRequest):
    return {"words": sorted(tokenize(request.text))}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(..., min_length=20),
):
    data = await resume.read()
    file_type = validate_file(data)
    resume_text = extract_text(data, file_type)

    try:
        profile = extract_resume_profile(resume_text)
        job = extract_job_requirements(job_description)
    except LLMError as error:
        logger.error("LLM extraction failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail="The AI analysis service is not available right now. Please try again in a minute.",
        )

    return analyze(profile, job)