"""Small RAG with a guard: find the best chunk, check the match, answer with a source, or say "I don't know".
Run:  python rag_guard_demo.py
Needs: pip install scikit-learn langchain-anthropic   and ANTHROPIC_API_KEY set (same terminal as before).
Retrieval uses TF-IDF so the demo is simple. In your real RAG, swap in your embeddings + FAISS.
"""
from dotenv import load_dotenv
load_dotenv()

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNKS = [
    "Items can be returned within 30 days of delivery.",
    "Items must be unused and in the original box.",
    "Refunds go back to the original payment method in 5 to 7 days.",
    "Shipping is free on orders above 50 dollars.",
    "Support is open Monday to Friday, 9am to 6pm.",
]
THRESHOLD = 0.25   # below this, the best chunk is too weak. Tune it on your own questions.
TOP_K = 1

vec = TfidfVectorizer(stop_words="english")
MATRIX = vec.fit_transform(CHUNKS)

def retrieve(question, k=TOP_K):
    scores = cosine_similarity(vec.transform([question]), MATRIX)[0]
    best = scores.argsort()[::-1][:k]
    return [(CHUNKS[i], float(scores[i])) for i in best]

def text_of(msg):
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")

def answer(question, model=None):
    hits = retrieve(question)
    chunk, score = hits[0]
    if score < THRESHOLD:                      # guard: weak match -> do not call the model
        return f"I don't know. (best match score {score:.2f} is below {THRESHOLD})"
    if model is None:
        from langchain_anthropic import ChatAnthropic
        model = ChatAnthropic(model="claude-sonnet-5-5")
    prompt = (
        "Answer using only the source below. Quote the source line. "
        "If the source does not answer the question, reply: I don't know.\n\n"
        f"Source: {chunk}\n\nQuestion: {question}"
    )
    return f"{text_of(model.invoke(prompt))}\nSOURCE: \"{chunk}\" (score {score:.2f})"

if __name__ == "__main__":
    for q in ["How long do refunds take?",
              "Do I need the original box to return something?",
              "How many days to return a gift card?",
              "Is there a student discount?"]:
        print(f"\nQ: {q}\nA: {answer(q)}")