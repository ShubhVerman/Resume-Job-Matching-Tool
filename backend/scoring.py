from sentence_transformers.util import cos_sim

from backend.embedder import EMBEDDER
from backend.schemas import AnalysisResponse, JobRequirements, ResumeProfile

SENIORITY_LEVELS = {"student": 0, "junior": 1, "mid": 2, "senior": 3}
SKILL_MATCH_THRESHOLD = 0.55


def match_skills(have: list[str], need: list[str]) -> tuple[list[str], list[str]]:
    if not need:
        return [], []
    if not have:
        return [], list(need)
    similarities = cos_sim(EMBEDDER.encode(need), EMBEDDER.encode(have))
    matched, missing = [], []
    for skill, row in zip(need, similarities):
        if float(row.max()) >= SKILL_MATCH_THRESHOLD:
            matched.append(skill)
        else:
            missing.append(skill)
    return matched, missing


def share(matched: list[str], need: list[str]) -> float | None:
    if not need:
        return None
    return len(matched) / len(need)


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


def build_feedback(missing_required: list[str], missing_nice: list[str],
                   profile: ResumeProfile, job: JobRequirements) -> list[str]:
    feedback = []

    if missing_required:
        feedback.append("Missing required skills: " + ", ".join(missing_required) + ".")
    elif job.required_skills:
        feedback.append("You cover all required skills.")

    if missing_nice:
        feedback.append("Nice-to-have skills you could add: " + ", ".join(missing_nice) + ".")

    if seniority_penalty(profile.seniority, job.seniority) > 0:
        if SENIORITY_LEVELS[profile.seniority] < SENIORITY_LEVELS[job.seniority]:
            feedback.append(f"The role looks {job.seniority}-level, your profile looks {profile.seniority}-level.")
        else:
            feedback.append(f"You may be overqualified: the role is {job.seniority}-level, "
                            f"your profile looks {profile.seniority}-level.")

    if job.min_years_experience:
        if profile.years_experience is None:
            feedback.append(f"The job asks for at least {job.min_years_experience:g} years of experience; "
                            f"your resume doesn't show professional experience yet.")
        elif years_penalty(profile.years_experience, job.min_years_experience) > 0:
            feedback.append(f"The job asks for at least {job.min_years_experience:g} years of experience; "
                            f"your resume shows {profile.years_experience:g}.")

    return feedback


def analyze(profile: ResumeProfile, job: JobRequirements) -> AnalysisResponse:
    matched_req, missing_req = match_skills(profile.skills, job.required_skills)
    matched_nice, missing_nice = match_skills(profile.skills, job.nice_to_have_skills)

    required = share(matched_req, job.required_skills)
    nice = share(matched_nice, job.nice_to_have_skills)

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

    return AnalysisResponse(
        fit_score=round(max(0.0, min(1.0, score)), 3),
        matched_required=matched_req,
        missing_required=missing_req,
        matched_nice_to_have=matched_nice,
        missing_nice_to_have=missing_nice,
        feedback=build_feedback(missing_req, missing_nice, profile, job),
        resume_profile=profile,
        job_requirements=job,
    )


def fit_score(profile: ResumeProfile, job: JobRequirements) -> float:
    return analyze(profile, job).fit_score