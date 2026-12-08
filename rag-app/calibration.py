"""
calibrate.py  -  find a sensible "minimum similarity" for our RAG app

WHY THIS EXISTS
Vector search ALWAYS returns something, even for questions our documents
cannot answer. So we need a cut-off:
    "if the best chunk scores below X, say 'I don't know'".

Instead of guessing X, we MEASURE it:
  1. ask questions our documents CAN answer    -> note the best score of each
  2. ask questions our documents CANNOT answer -> note the best score of each
  3. pick X somewhere between the two groups

Run from INSIDE the rag-app folder:   python calibrate.py
"""

import time
import chromadb
from google import genai
from google.genai.errors import ServerError, ClientError

# Must be the SAME embedding model that ingest.py used
EMBED_MODEL = "gemini-embedding-001"
MIN_SIMILARITY = 0.60

client = genai.Client()  # reads the GEMINI_API_KEY environment variable
db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_collection("knowledge")

# Questions that our notes CAN answer.
# Edit these so each one is really covered by YOUR knowledge files.
IN_SCOPE = [
    "What did I learn about temperature?",
    "What do status codes 502 and 503 mean in my triage API?",
    "What happened when max_output_tokens was set to 30?",
    "How do I run the Docker container?",
    "How many numbers does one embedding have?",
    "How similar were cat and kitten in the cosine practice?",
    "Why did retries not help with the small token limit?",
    "What did the semantic search find for forgot my credentials?",
]

# Questions that our notes CANNOT answer (nothing about these anywhere)
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "Who won the cricket world cup?",
    "Give me a recipe for chicken biryani",
    "How do I invest in mutual funds?",
    "Explain quantum physics",
]


def embed_many(texts):
    """Turns a list of texts into a list of embeddings, using ONE api call."""
    for attempt in range(5):
        try:
            response = client.models.embed_content(model=EMBED_MODEL, contents=texts)
            # response.embeddings is a list with one item per text:
            #   [ ContentEmbedding(values=[0.01, -0.04, ...]), ContentEmbedding(values=[...]), ... ]
            vectors = [item.values for item in response.embeddings]

            # Safety check from Day 3: one embedding per text, or something is wrong
            if len(vectors) != len(texts):
                raise ValueError(f"Sent {len(texts)} texts but got {len(vectors)} embeddings")
            return vectors
        except (ServerError, ClientError) as error:
            if isinstance(error, ClientError) and error.code != 429:
                raise  # a different kind of error, so don't hide it
            wait = 10 * (attempt + 1)
            print(f"  Gemini is busy (code {error.code}). Waiting {wait} seconds...")
            time.sleep(wait)
    raise RuntimeError("Gemini did not respond after 5 tries")


def best_match(vector):
    """Returns (similarity, source, chunk_number) of the single closest chunk."""
    result = collection.query(
        query_embeddings=[vector],
        n_results=1,
        include=["distances", "metadatas"],
    )
    # result looks like this (made-up values):
    # {
    #   "ids":       [["knowledge/readme_d1.md-0"]],
    #   "distances": [[0.376]],                                # smaller = closer
    #   "metadatas": [[{"source": "readme_d1.md", "chunk": 0}]]
    # }
    distance = result["distances"][0][0]
    meta = result["metadatas"][0][0]
    similarity = 1 - distance  # our collection uses cosine distance, so this gives cosine similarity
    return similarity, meta["source"], meta["chunk"]


# Embed every question in ONE call (cheaper and faster than 13 separate calls)
all_questions = IN_SCOPE + OUT_OF_SCOPE
all_vectors = embed_many(all_questions)

in_scores = []
out_scores = []

print("QUESTIONS WE CAN ANSWER")
for question, vector in zip(IN_SCOPE, all_vectors[: len(IN_SCOPE)]):
    similarity, source, chunk = best_match(vector)
    in_scores.append(similarity)
    print(f"  {similarity:.3f} | {source} #{chunk} | {question}")


print("\nQUESTIONS WE CANNOT ANSWER")
for question, vector in zip(OUT_OF_SCOPE, all_vectors[len(IN_SCOPE):]):
    similarity, source, chunk = best_match(vector)
    out_scores.append(similarity)
    print(f"  {similarity:.3f} | {source} #{chunk} | {question}")

# Compare the two groups
lowest_in = min(in_scores)     # the weakest score among questions we SHOULD answer
highest_out = max(out_scores)  # the strongest score among questions we should REFUSE

print("\nSUMMARY")
print(f"  lowest score among answerable questions : {lowest_in:.3f}")
print(f"  highest score among unanswerable ones   : {highest_out:.3f}")

if lowest_in > highest_out:
    suggested = (lowest_in + highest_out) / 2  # halfway between the two groups
    print(f"  Clean gap found. Suggested MIN_SIMILARITY = {suggested:.2f}")
else:
    print("  The two groups OVERLAP, so no single cut-off separates them cleanly.")
    print("  A threshold will either refuse good questions or accept bad ones.")
    print("  (Better chunking or a re-ranking step can help. That is for later.)")

print(f"\n  Based on only {len(in_scores)} + {len(out_scores)} questions, so treat it as a starting point.")

