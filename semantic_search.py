# Semantic search with Gemini and Chroma

import time
import chromadb
from google import genai
from google.genai.errors import ServerError, ClientError

client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"   # if this errors, try "gemini-embedding-001"

SENTENCES = [
    "How do I get a refund for my annual plan?",
    "I was charged twice this month.",
    "My invoice has the wrong company name.",
    "The app crashes every time I open settings.",
    "The dashboard is very slow today.",
    "I can't log in after the latest update.",
    "How do I reset my password?",
    "Please change the email address on my account.",
    "How do I delete my account permanently?",
    "What is the best way to learn Python quickly?",
    "Which books are good for beginners in machine learning?",
    "A simple recipe for tomato pasta with garlic.",
    "How long should I boil eggs for a soft yolk?",
    "The best time to visit Chennai is between November and February.",
    "Marina Beach is crowded on weekends.",
    "India won the cricket match by five wickets.",
    "The football final goes to penalties tonight.",
    "What are the symptoms of seasonal flu?",
    "Drink plenty of water and rest when you have a fever.",
    "Mutual funds invest money in a mix of stocks and bonds.",
]


def embed(texts):
    """Embed a list of texts in ONE API call. Retries on 429 / 503."""
    for attempt in range(5):
        try:
            res = client.models.embed_content(model=EMBED_MODEL, contents=texts)
            vecs = [e.values for e in res.embeddings]
            if len(vecs) != len(texts):
                raise ValueError(f"Expected {len(texts)} embeddings, got {len(vecs)}")
            return vecs
        except (ServerError, ClientError) as e:
            if isinstance(e, ClientError) and e.code != 429:
                raise
            wait = 10 * (attempt + 1)
            print(f"  limit or busy (code {e.code}), waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError("embedding service unavailable")


# 1. Embed all sentences once
vectors = embed(SENTENCES)
print("sentences:", len(vectors), "| numbers per embedding:", len(vectors[0]))

# 2. Store them in Chroma (in memory, so re-running never causes duplicates)
chroma = chromadb.EphemeralClient()
col = chroma.create_collection(
    name="sentences", metadata={"hnsw:space": "cosine"}
)
col.add(
    ids=[f"s{i}" for i in range(len(SENTENCES))],
    documents=SENTENCES,
    embeddings=vectors,
)


# 3. Search by meaning
def search(query, k=5):
    qv = embed([query])[0]
    res = col.query(query_embeddings=[qv], n_results=k)
    print(f"\nQUERY: {query}")
    for doc, dist in zip(res["documents"][0], res["distances"][0]):
        print(f"  similarity {1 - dist:.3f}  |  {doc}")


QUERIES = [
    "money back",
    "app keeps freezing",
    "forgot my credentials",
    "cooking pasta",
    "who won the game",
    "feeling sick",
    "investing my savings",
    "quantum physics lecture notes"
    ]
for q in QUERIES:
    search(q)
    time.sleep(5)  # each query is one API request; stay under 15 per minute