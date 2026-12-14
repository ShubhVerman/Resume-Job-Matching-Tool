import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Resume-Job Matcher", page_icon="📄")
st.title("Resume-Job Matcher")
st.write("Upload your resume and paste a job description to see how well they match.")

resume_file = st.file_uploader("Your resume (PDF or DOCX)", type=["pdf", "docx"])
job_description = st.text_area("Job description", height=200)

if st.button("Analyze match"):
    if resume_file is None or len(job_description.strip()) < 20:
        st.warning("Please upload a resume and paste a job description (at least 20 characters).")
    else:
        try:
            with st.spinner("Analyzing..."):
                response = requests.post(
                    f"{API_URL}/match-file",
                    files={"resume": (resume_file.name, resume_file.getvalue(), resume_file.type)},
                    data={"job_description": job_description},
                    timeout=120,
                )
        except requests.exceptions.ConnectionError:
            st.error("Can't reach the backend. Is the FastAPI server running?")
            st.stop()

        if response.status_code == 200:
            result = response.json()
            col1, col2, col3 = st.columns(3)
            col1.metric("Word overlap", f"{result['match_score']:.0%}")
            col2.metric("TF-IDF", f"{result['tfidf_score']:.0%}")
            col3.metric("Embeddings", f"{result['embedding_score']:.0%}")

            st.subheader("Missing words")
            st.write(", ".join(result["missing_words"]) or "None")
        else:
            st.error(f"Error {response.status_code}: {response.json().get('detail')}")