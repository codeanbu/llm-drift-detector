"""
Module 1: Text -> Vector -> Cosine Similarity

We start with TF-IDF (you already know this) as a stand-in for real embeddings,
because it needs zero API calls and zero downloads -- pure math, runs instantly.

Once you're comfortable, we'll swap get_similarity() to call a real embedding
model (Voyage AI, OpenAI, or Anthropic's future embeddings endpoint) -- the
rest of the pipeline (variance, drift detection) won't need to change at all.
That's the point of isolating this in its own function.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from itertools import combinations


def get_similarity(text_a: str, text_b: str) -> float:
    """
    Turn two texts into vectors and return their cosine similarity (0 to 1).

    NOTE: TF-IDF here is fit on just these two documents, which is a
    simplification -- in the real pipeline we'll fit the vectorizer on
    a larger corpus of outputs first. Fine for learning the mechanic.
    """
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([text_a, text_b])
    sim = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])
    return float(sim[0][0])


def run_with_variance_demo(outputs: list) -> dict:
    """
    Given N outputs (e.g., from running the same prompt N times),
    compute pairwise similarity across all of them -> mean + std dev.

    This mean/std dev pair becomes the model's "noise floor" --
    how much it naturally varies with ZERO real change in the prompt.
    """
    sims = []
    for text_a, text_b in combinations(outputs, 2):
        sims.append(get_similarity(text_a, text_b))

    return {
        "mean_similarity": float(np.mean(sims)),
        "std_dev": float(np.std(sims)),
        "min_similarity": float(np.min(sims)),
        "n_comparisons": len(sims),
    }


if __name__ == "__main__":
    # --- Try it yourself: run `python src/variance.py` ---

    # Case 1: near-identical meaning, different words (should be LOW under TF-IDF,
    # this is exactly the weakness that will motivate switching to real embeddings)
    a = "The cat sat quietly on the mat."
    b = "A feline rested calmly on the rug."
    print("Paraphrase pair similarity (TF-IDF):", get_similarity(a, b))

    # Case 2: same words, same meaning
    c = "The stock market rose sharply today."
    d = "The stock market rose sharply today."
    print("Identical pair similarity:", get_similarity(c, d))

    # Case 3: simulate 4 runs of the "same" prompt with minor wording noise
    runs = [
        "Paris is the capital of France.",
        "The capital of France is Paris.",
        "France's capital city is Paris.",
        "Paris, France's capital, is a major European city.",
    ]
    print("\nNoise floor across 4 'same prompt' runs:")
    print(run_with_variance_demo(runs))
