from fastapi import FastAPI

app = FastAPI(title="Resume-Job Matching API", version="0.1.0")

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