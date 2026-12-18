import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Resume-Job Matcher", page_icon="📄")
st.title("Resume-Job Matcher")
st.write("Upload your resume and paste a job description to see how well you fit the role.")

resume_file = st.file_uploader("Your resume (PDF or DOCX)", type=["pdf", "docx"])
job_description = st.text_area("Job description", height=200)


# Turn the score into words a user understands
def verdict(score: float) -> str:
    if score >= 0.75:
        return "Strong match"
    if score >= 0.5:
        return "Partial match"
    return "Weak match"


# Get the error message from a failed response 
def error_message(response: requests.Response) -> str:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


# Show one skill section: candidate has vs missing
def show_skills(title: str, matched: list[str], missing: list[str]) -> None:
    st.subheader(title)
    if not matched and not missing:
        st.caption("None listed in the job description.")
        return
    left, right = st.columns(2)
    left.markdown("**✅ You have**")
    left.markdown("\n".join(f"- {skill}" for skill in matched) or "—")
    right.markdown("**❌ Missing**")
    right.markdown("\n".join(f"- {skill}" for skill in missing) or "—")


if st.button("Analyze match", type="primary"):
    # 1. Check the input
    if resume_file is None or len(job_description.strip()) < 20:
        st.warning("Please upload a resume and paste a job description (at least 20 characters).")
        st.stop()

    # 2. Call the backend
    try:
        with st.spinner("Reading your resume and the job with AI... this can take a few seconds."):
            response = requests.post(
                f"{API_URL}/analyze",
                files={"resume": (resume_file.name, resume_file.getvalue(), resume_file.type)},
                data={"job_description": job_description},
                timeout=120,
            )
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the backend. Is the FastAPI server running?")
        st.stop()
    except requests.exceptions.Timeout:
        st.error("The analysis took too long. Please try again.")
        st.stop()

    # 3. Handle errors from the backend
    if response.status_code != 200:
        st.error(f"Error {response.status_code}: {error_message(response)}")
        st.stop()

    # 4. Show the result
    result = response.json()
    score = result["fit_score"]

    st.metric("Fit score", f"{score:.0%}")
    st.progress(score)
    st.markdown(f"**{verdict(score)}**")

    st.subheader("Feedback")
    for line in result["feedback"]:
        st.info(line)

    show_skills("Required skills", result["matched_required"], result["missing_required"])
    show_skills("Nice-to-have skills", result["matched_nice_to_have"], result["missing_nice_to_have"])

    with st.expander("What the AI extracted"):
        profile = result["resume_profile"]
        job = result["job_requirements"]
        left, right = st.columns(2)

        left.markdown("**From your resume**")
        left.write(", ".join(profile["skills"]) or "—")
        left.caption(f"Seniority: {profile['seniority']} · "
                     f"Years: {profile['years_experience'] or 'not stated'} · "
                     f"Role: {profile['current_role'] or 'not stated'}")

        right.markdown("**From the job**")
        right.write("Required: " + (", ".join(job["required_skills"]) or "—"))
        right.write("Nice to have: " + (", ".join(job["nice_to_have_skills"]) or "—"))
        right.caption(f"Seniority: {job['seniority']} · "
                      f"Min. years: {job['min_years_experience'] or 'not stated'} · "
                      f"Role: {job['role'] or 'not stated'}")