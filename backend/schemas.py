from pydantic import BaseModel, Field


class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=20)
    job_description: str = Field(..., min_length=20)


class MatchResponse(BaseModel):
    match_score: float
    tfidf_score: float
    embedding_score: float
    matched_words: list[str]
    missing_words: list[str]

class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)