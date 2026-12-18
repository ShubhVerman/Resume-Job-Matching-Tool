import os
import hashlib
import json
from pathlib import Path
from dotenv import load_dotenv
from groq import APIError, Groq
from pydantic import BaseModel, ValidationError
from backend.schemas import JobRequirements, ResumeProfile


load_dotenv()

MODEL = "openai/gpt-oss-20b"
client = Groq(api_key=os.environ["GROQ_API_KEY"])

CACHE_FILE = Path(__file__).parent.parent / "data" / "llm_cache.json"


def load_cache() -> dict:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


CACHE = load_cache()


def cache_key(system_prompt: str, text: str) -> str:
    raw = f"{MODEL}\n{system_prompt}\n{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def ask_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content

RESUME_PROMPT = """You extract facts from a resume.
Return ONLY a JSON object with exactly these keys:
- "skills": list of skills the person ACTUALLY has, in lowercase.
  Include technical skills, tools AND spoken languages (e.g. "english", "german").
  Do NOT include skills they say they lack, e.g. "no experience with X".
- "years_experience": total years of professional experience as a number, or null if not stated.
- "seniority": one of "student", "junior", "mid", "senior", "unknown".
- "current_role": their current or most recent job title, or null."""

JOB_PROMPT = """You extract requirements from a job description.
Return ONLY a JSON object with exactly these keys:
- "required_skills": skills the job clearly REQUIRES, in lowercase.
- "nice_to_have_skills": skills marked as a plus, nice to have, or optional, in lowercase.
- "min_years_experience": minimum years of experience required as a number, or null if not stated.
- "seniority": one of "student", "junior", "mid", "senior", "unknown".
- "role": the job title, or null."""


class LLMError(Exception):
    pass

def strict_schema(schema: type[BaseModel]) -> dict:
    json_schema = schema.model_json_schema()
    for field in json_schema["properties"].values():
        field.pop("default", None)
        field.pop("title", None)
    json_schema["required"] = list(json_schema["properties"])
    json_schema["additionalProperties"] = False
    return json_schema

def extract_structured(system_prompt: str, text: str, schema: type[BaseModel]) -> BaseModel:
    key = cache_key(system_prompt, text)
    if key in CACHE:
        return schema.model_validate(CACHE[key])

    last_error = None
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                temperature=0,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "strict": True,
                        "schema": strict_schema(schema),
                    },
                },
            )
            result = schema.model_validate_json(response.choices[0].message.content)
            CACHE[key] = result.model_dump()
            CACHE_FILE.write_text(json.dumps(CACHE, indent=2), encoding="utf-8")
            return result
        except (APIError, ValidationError) as error:
            last_error = error
    raise LLMError(f"LLM extraction failed after 2 attempts: {last_error}")

def extract_resume_profile(resume_text: str) -> ResumeProfile:
    return extract_structured(RESUME_PROMPT, resume_text, ResumeProfile)


def extract_job_requirements(job_text: str) -> JobRequirements:
    return extract_structured(JOB_PROMPT, job_text, JobRequirements)

if __name__ == "__main__":
    pairs = {
        28: ("Senior Data Scientist with 10 years of experience leading a team of data scientists. Python, SQL, machine learning.",
             "Working student Data Science: support our team with Python, SQL and machine learning tasks, 20 hours per week."),
        29: ("Marketing manager. No experience with Python, SQL or machine learning yet, but interested in data science.",
             "Data Scientist: Python, SQL and machine learning experience required."),
    }
    for pair_id, (resume, job) in pairs.items():
        print(pair_id, "RESUME", extract_resume_profile(resume).model_dump())
        print(pair_id, "JOB   ", extract_job_requirements(job).model_dump())
        print()