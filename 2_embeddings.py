"""
STAGE 1 — EXERCISE 2: EMBEDDINGS + COSINE SIMILARITY
======================================================
This script shows how AI converts text into numbers (embeddings)
and measures how similar two pieces of text are in meaning.

This is the foundation of RAG (Stage 3) — "chat with your docs"
works by finding which paragraphs are most similar to your question.
"""

from sentence_transformers import SentenceTransformer
import numpy as np

# Load a small, fast embedding model (downloads ~80MB on first run)
# "all-MiniLM-L6-v2" is a popular open-source model from Hugging Face.
# It converts any text into a list of 384 numbers.
print("Loading embedding model (downloads ~80MB on first run)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded!\n")


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Measures how similar two embedding vectors are.
    Think of it as measuring the angle between two arrows in 384-dimensional space.

    Result:
      1.0  = identical meaning
      0.7+ = very similar
      0.5  = somewhat related
      ~0   = unrelated
    """
    dot_product = np.dot(vec_a, vec_b)
    magnitude = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    return dot_product / magnitude


def compare(text_a: str, text_b: str):
    """Embeds two texts and shows their similarity score."""
    emb_a = model.encode(text_a)
    emb_b = model.encode(text_b)
    score = cosine_similarity(emb_a, emb_b)
    bar = "█" * int(score * 30)
    print(f"  A: {repr(text_a)}")
    print(f"  B: {repr(text_b)}")
    print(f"  Similarity: {score:.3f}  {bar}")
    print()


print("=" * 60)
print("PART 1: WHAT DOES AN EMBEDDING LOOK LIKE?")
print("=" * 60)
sample = "I love learning about AI"
embedding = model.encode(sample)
print(f"\nText: {repr(sample)}")
print(f"Embedding shape: {embedding.shape}  (384 numbers)")
print(f"First 8 numbers: {embedding[:8].round(4)}")
print(f"These 384 numbers are the text's 'location' in meaning-space.\n")


print("=" * 60)
print("PART 2: SIMILAR MEANINGS → SIMILAR NUMBERS")
print("=" * 60)
print()

# Group 1: synonyms / paraphrases — should be very high
print("--- Group 1: Same meaning, different words ---")
compare("I love dogs", "I adore puppies")
compare("The car is fast", "The vehicle moves quickly")

# Group 2: same topic but different angle — should be medium
print("--- Group 2: Same topic, different angle ---")
compare("I love dogs", "Dogs can be aggressive")
compare("Python is a programming language", "Java is used for software development")

# Group 3: unrelated — should be low
print("--- Group 3: Unrelated ---")
compare("I love dogs", "The stock market crashed today")
compare("Python is a programming language", "I enjoy eating pizza")


print("=" * 60)
print("PART 3: SEMANTIC SEARCH — the heart of RAG")
print("=" * 60)
print()

# Simulate a mini knowledge base (like paragraphs in a document)
knowledge_base = [
    "Python is a high-level programming language known for its simplicity.",
    "Machine learning models learn patterns from data.",
    "The Eiffel Tower is located in Paris, France.",
    "Neural networks are inspired by the human brain.",
    "FastAPI is a modern Python web framework for building APIs.",
    "Paris is one of the most visited cities in the world.",
    "Deep learning uses multiple layers of neural networks.",
    "Docker packages applications into portable containers.",
]

# A user question
query = "How do neural networks work?"

print(f"Query: {repr(query)}")
print(f"\nSearching through {len(knowledge_base)} paragraphs...\n")

# Embed everything
query_emb = model.encode(query)
doc_embeddings = model.encode(knowledge_base)

# Score each paragraph against the query
scores = []
for i, (doc, doc_emb) in enumerate(zip(knowledge_base, doc_embeddings)):
    score = cosine_similarity(query_emb, doc_emb)
    scores.append((score, doc))

# Sort by score (highest first)
scores.sort(reverse=True)

print("Results ranked by semantic similarity:")
for rank, (score, doc) in enumerate(scores, 1):
    bar = "█" * int(score * 25)
    print(f"  #{rank} [{score:.3f}] {bar}")
    print(f"      {doc}")

print("\nKey insight: In RAG, we'd take the top 2-3 results")
print("and include them as context when calling the LLM.")
print("This is why RAG 'knows' about your documents!")
