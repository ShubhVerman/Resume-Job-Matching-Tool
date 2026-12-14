from backend.schemas import JobRequirements, ResumeProfile
from sentence_transformers.util import cos_sim

from backend.embedder import EMBEDDER

SENIORITY_LEVELS = {"student": 0, "junior": 1, "mid": 2, "senior": 3}
SKILL_MATCH_THRESHOLD = 0.55

def coverage(have: list[str], need: list[str]) -> float | None:
    if not need:
        return None
    if not have:
        return 0.0
    have_vectors = EMBEDDER.encode(have)
    need_vectors = EMBEDDER.encode(need)
    similarities = cos_sim(need_vectors, have_vectors)
    covered = sum(1 for row in similarities if float(row.max()) >= SKILL_MATCH_THRESHOLD)
    return covered / len(need)

def seniority_penalty(resume_level: str, job_level: str) -> float:
    if resume_level not in SENIORITY_LEVELS or job_level not in SENIORITY_LEVELS:
        return 0.0
    gap = SENIORITY_LEVELS[resume_level] - SENIORITY_LEVELS[job_level]
    if gap < 0:
        return 0.15 * -gap
    if gap >= 2:
        return 0.2 * (gap - 1)
    return 0.0


def years_penalty(have: float | None, need: float | None) -> float:
    if have is None or need is None or have >= need:
        return 0.0
    return min(0.3, 0.1 * (need - have))


def fit_score(profile: ResumeProfile, job: JobRequirements) -> float:
    required = coverage(profile.skills, job.required_skills)
    nice = coverage(profile.skills, job.nice_to_have_skills)

    if required is None and nice is None:
        base = 0.5
    elif required is None:
        base = nice
    elif nice is None:
        base = required
    else:
        base = 0.8 * required + 0.2 * nice

    score = (
        base
        - seniority_penalty(profile.seniority, job.seniority)
        - years_penalty(profile.years_experience, job.min_years_experience)
    )
    return round(max(0.0, min(1.0, score)), 3)