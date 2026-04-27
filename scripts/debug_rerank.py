"""Test the reranker on the known-failing query end-to-end."""
from sentence_transformers import CrossEncoder
from src.vectorstore import get_vectorstore

vs = get_vectorstore("pdf_chunks")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

query = "how many employees does Apple have"

# Step 1: Get a wide candidate pool
candidates = vs.similarity_search_with_score(query, k=50)
print(f"Bi-encoder retrieved {len(candidates)} candidates")

# Step 2: Find where the headcount chunk ranks pre-rerank
for rank, (doc, dist) in enumerate(candidates, 1):
    if "161,000" in doc.page_content:
        print(f"\n>>> Headcount chunk found at bi-encoder rank {rank}, distance {dist:.4f}")
        break
else:
    print("\n>>> Headcount chunk NOT in top-50 from bi-encoder!")

# Step 3: Rerank
docs = [doc for doc, _ in candidates]
pairs = [[query, doc.page_content] for doc in docs]
rerank_scores = reranker.predict(pairs)

reranked = sorted(zip(docs, rerank_scores), key=lambda x: x[1], reverse=True)

# Step 4: Show top 5 after reranking
print(f"\nTop 5 after reranking:")
for rank, (doc, score) in enumerate(reranked[:5], 1):
    has_headcount = "161,000" in doc.page_content
    marker = "  👈 HEADCOUNT CHUNK" if has_headcount else ""
    page = doc.metadata.get("page", "?")
    preview = doc.page_content[:80].replace("\n", " ")
    print(f"  {rank}. [score={score:+.3f}] p{page}: {preview}...{marker}")

# Step 5: Where does headcount rank post-rerank?
for rank, (doc, score) in enumerate(reranked, 1):
    if "161,000" in doc.page_content:
        print(f"\n>>> After reranking, headcount chunk is at rank {rank}, score {score:+.3f}")
        break