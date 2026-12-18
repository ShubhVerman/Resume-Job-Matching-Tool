from typing import Literal

from pydantic import BaseModel, Field, field_validator


# API request/response models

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


# Cleaning helpers 

def clean_list(items: list[str]) -> list[str]:
    return sorted({item.strip().lower() for item in items if item.strip()})


def clean_text(value: str | None) -> str | None:
    return value.strip().lower() if value else None


# LLM extraction models

class ResumeProfile(BaseModel):
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    seniority: Literal["student", "junior", "mid", "senior", "unknown"] = "unknown"
    current_role: str | None = None

    @field_validator("skills")
    @classmethod
    def normalize_skills(cls, value: list[str]) -> list[str]:
        return clean_list(value)

    @field_validator("current_role")
    @classmethod
    def normalize_role(cls, value: str | None) -> str | None:
        return clean_text(value)


class JobRequirements(BaseModel):
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years_experience: float | None = None
    seniority: Literal["student", "junior", "mid", "senior", "unknown"] = "unknown"
    role: str | None = None

    @field_validator("required_skills", "nice_to_have_skills")
    @classmethod
    def normalize_skills(cls, value: list[str]) -> list[str]:
        return clean_list(value)

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str | None) -> str | None:
        return clean_text(value)
    
    # Analysis result

class AnalysisResponse(BaseModel):
    fit_score: float
    matched_required: list[str]
    missing_required: list[str]
    matched_nice_to_have: list[str]
    missing_nice_to_have: list[str]
    feedback: list[str]
    resume_profile: ResumeProfile
    job_requirements: JobRequirements