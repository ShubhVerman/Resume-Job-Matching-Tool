import json
import time

from scipy.stats import spearmanr

from backend.llm import extract_job_requirements, extract_resume_profile
from backend.main import DATA_DIR, compute_match
from backend.scoring import fit_score


def main():
    with open(DATA_DIR / "eval_pairs.json", encoding="utf-8") as f:
        pairs = json.load(f)

    human, overlap, tfidf, embed, llm = [], [], [], [], []

    print(f"{'id':>3}  {'human':>5}  {'overlap':>7}  {'tfidf':>6}  {'embed':>6}  {'llm':>5}")
    for pair in pairs:
        if pair["human_score"] is None:
            raise ValueError(f"Pair {pair['id']} has no human_score yet")

        result = compute_match(pair["resume"], pair["job"])

        profile = extract_resume_profile(pair["resume"])
        time.sleep(2)
        job = extract_job_requirements(pair["job"])
        time.sleep(2)
        llm_score = fit_score(profile, job)

        human.append(pair["human_score"])
        overlap.append(result.match_score)
        tfidf.append(result.tfidf_score)
        embed.append(result.embedding_score)
        llm.append(llm_score)

        print(f"{pair['id']:>3}  {pair['human_score']:>5}  {result.match_score:>7}  "
              f"{result.tfidf_score:>6}  {result.embedding_score:>6}  {llm_score:>5}")

    print()
    methods = [("Word overlap", overlap), ("TF-IDF", tfidf), ("Embeddings", embed), ("LLM facts", llm)]
    for name, scores in methods:
        rho, _ = spearmanr(human, scores)
        print(f"{name:<13} agreement with me (Spearman): {rho:.2f}")

if __name__ == "__main__":
    main()