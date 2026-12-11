"""RAG evaluation: count how often the right chunk is found, and how often a bad question is blocked.
Run:  python RagEval.py
Needs: pip install scikit-learn      (no API key, no model call, runs in about 1 second)
Same 5 chunks and same TF-IDF retrieval as Rag_gurdDemo.py — reused from there.
In your real RAG, replace retrieve() with your own retriever (embeddings + FAISS) and keep the rest.
"""
from dotenv import load_dotenv
load_dotenv()

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNKS = [
    "Items can be returned within 30 days of delivery.",
    "Items must be unused and in the original box.",
    "Refunds go back to the original payment method in 5 to 7 days.",
    "Shipping is free on orders above 50 dollars.",
    "Support is open Monday to Friday, 9am to 6pm.",
]

vec = TfidfVectorizer(stop_words="english")
MATRIX = vec.fit_transform(CHUNKS)

# Test set: (question, index of the right chunk). None = the answer is NOT in the text.
TESTS = [
    ("How long do I have to return an item?", 0),
    ("What is the return window after delivery?", 0),
    ("Does the item need its original box?", 1),
    ("Can I return something I already used?", 1),
    ("When will I get my refund?", 2),
    ("How many days do refunds take?", 2),
    ("Which payment method gets the refund?", 2),
    ("Is shipping free?", 3),
    ("How much do I need to spend for free shipping?", 3),
    ("When is support open?", 4),
    ("Is there a student discount?", None),
    ("How many days to return a gift card?", None),
    ("Do you ship to Canada?", None),
    ("What is the warranty on electronics?", None),
]

def retrieve(question):
    """Return all chunk indexes, best first, with their scores."""
    scores = cosine_similarity(vec.transform([question]), MATRIX)[0]
    order = scores.argsort()[::-1]
    return [(int(i), float(scores[i])) for i in order]

def evaluate(threshold):
    answerable = [(q, g) for q, g in TESTS if g is not None]
    unanswerable = [(q, g) for q, g in TESTS if g is None]
    hit1 = hit3 = 0
    rr = 0.0
    blocked_good = 0          # good question wrongly blocked by the threshold
    misses = []
    for q, g in answerable:
        ranked = retrieve(q)
        ids = [i for i, _ in ranked]
        pos = ids.index(g) + 1
        hit1 += pos == 1
        hit3 += pos <= 3
        rr += 1 / pos
        if ranked[0][1] < threshold:
            blocked_good += 1
        if pos != 1:
            misses.append((q, ranked[0][1], CHUNKS[ids[0]]))
    blocked_bad = 0           # bad question correctly blocked
    leaked = []
    for q, _ in unanswerable:
        best_i, best_s = retrieve(q)[0]
        if best_s < threshold:
            blocked_bad += 1
        else:
            leaked.append((q, best_s, CHUNKS[best_i]))
    return dict(n=len(answerable), m=len(unanswerable), hit1=hit1, hit3=hit3, mrr=rr / len(answerable),
                blocked_good=blocked_good, blocked_bad=blocked_bad, leaked=leaked, misses=misses)

if __name__ == "__main__":
    base = evaluate(0.25)
    n, m = base["n"], base["m"]
    print(f"\nTest set: {n} questions with an answer, {m} questions with NO answer\n")
    print("1) Did search find the right chunk?  (questions with an answer)")
    print(f"   Hit@1 : {base['hit1']}/{n}   (right chunk ranked first)")
    print(f"   Hit@3 : {base['hit3']}/{n}   (right chunk in the top 3)")
    print(f"   MRR   : {base['mrr']:.2f}   (1.00 = always first)")
    for q, s, c in base["misses"]:
        print(f"   MISS  : {q!r} -> got {c!r} (score {s:.2f})")
    print("\n2) Did the guard block the questions with NO answer?  (threshold 0.25)")
    print(f"   Blocked: {base['blocked_bad']}/{m}")
    for q, s, c in base["leaked"]:
        print(f"   LEAK  : {q!r} passed with score {s:.2f} -> {c!r}")
    print("\n3) The trade-off: move the threshold and count both mistakes")
    print("   threshold | good questions blocked | bad questions blocked")
    for t in (0.10, 0.20, 0.25, 0.30, 0.40, 0.50):
        r = evaluate(t)
        print(f"   {t:>9.2f} | {r['blocked_good']:>2}/{n} wrongly blocked     | {r['blocked_bad']:>2}/{m} blocked")
    print()