"""Debug: prove or disprove that the retriever finds the headcount chunk."""
from src.config import get_config
from src.vectorstore import get_embeddings, get_vectorstore

config = get_config()
embeddings = get_embeddings()
vs = get_vectorstore("pdf_chunks")  # match your collection name

queries = [
    "how many employees does Apple have",
    "Apple workforce size",
    "full-time equivalent employees",
    "Apple Human Capital",
]

for q in queries:
    print(f"\n{'=' * 80}\nQUERY: {q}\n{'=' * 80}")
    results = vs.similarity_search_with_score(q, k=50)
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        preview = doc.page_content[:90].replace("\n", " ")
        has_headcount = "161,000" in doc.page_content
        marker = "  👈 THE CHUNK" if has_headcount else ""
        print(f"  {i:2d}. [{score:.4f}] {source} p{page}: {preview}...{marker}")