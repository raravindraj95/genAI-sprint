"""
ask.py  -  RAG V0 (the simplest version of "chat with my documents")

THE FLOW (what happens every time you ask a question)
  1. You type a question
  2. We turn the question into numbers (an embedding) using Gemini
  3. We ask Chroma: "which 3 stored chunks are closest to these numbers?"
  4. We paste those 3 chunks + the question into one prompt
  5. Gemini reads the prompt and writes the answer
  6. We print the answer and the chunks it was based on

Before running: run ingest.py first (it builds the chroma_db folder).
Run this file from INSIDE the rag-app folder: python ask.py
"""

import time
import chromadb
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
TOP_K = 1

client = genai.Client()

# Open the Chroma database that ingest.py created (the "chroma_db" folder)
db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_collection("knowledge")


# ---------- Helper: retry when Gemini is busy ----------

def call_with_retry(action):
    """
    Runs `action` (a small function that makes the Gemini call).
    If Gemini says "too many requests" (429) or "server busy" (503),
    we wait a little and try again, up to 5 times.
    """
    for attempt in range(5):
        try:
            return action()
        except (ServerError, ClientError) as error:
            # ClientError covers many problems (bad request, wrong key...).
            # Only 429 is worth retrying, so anything else is raised straight away.
            if isinstance(error, ClientError) and error.code != 429:
                raise
            wait = 10 * (attempt + 1)  # wait 10s, then 20s, then 30s...
            print(f"  Gemini is busy (code {error.code}). Waiting {wait} seconds...")
            time.sleep(wait)
    raise RuntimeError("Gemini did not respond after 5 tries")


# ---------- Step 2: turn the question into numbers ----------

def embed_question(question):
    # "lambda:" just means "a tiny function to run later", so call_with_retry can re-run it
    response = call_with_retry(
        lambda: client.models.embed_content(model=EMBED_MODEL, contents=[question])
    )
    # `response` looks like this (shortened):
    #   response.embeddings = [ ContentEmbedding(values=[0.0123, -0.0456, 0.0789, ...3072 numbers...]) ]
    # We sent ONE question, so we take the first (and only) embedding.
    return response.embeddings[0].values


# ---------- Step 3: find the closest chunks in Chroma ----------

def find_relevant_chunks(question_vector):
    result = collection.query(
        query_embeddings=[question_vector],  # a list, because Chroma can search many questions at once
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    # `result` is a dictionary. Every value is a LIST OF LISTS:
    #   outer list = one entry per question (we asked only one, so we always use [0])
    #   inner list = the TOP_K matches for that question, best match first
    #
    # Example (made-up values, but the shape is real):
    # {
    #   "ids":       [["knowledge/readme_d1.md-0", "knowledge/readme_d2.md-2", "knowledge/readme_d3.md-1"]],
    #   "documents": [["Day 1: LLM basics ...", "Findings ...", "Docker ..."]],      # the chunk text
    #   "metadatas": [[{"source": "readme_d1.md", "chunk": 0}, {...}, {...}]],       # where each chunk came from
    #   "distances": [[0.376, 0.392, 0.397]]   # smaller = closer. similarity = 1 - distance
    # }

    # Let's turn that into a simple list that is easy to read:
    chunks = []
    for i in range(len(result["documents"][0])):
        chunks.append({
            "text": result["documents"][0][i],
            "source": result["metadatas"][0][i]["source"],
            "chunk_number": result["metadatas"][0][i]["chunk"],
            "similarity": 1 - result["distances"][0][i],
        })
    # One item of `chunks` looks like this:
    # {"text": "Day 1: LLM basics ...", "source": "readme_d1.md", "chunk_number": 0, "similarity": 0.624}
    return chunks


# ---------- Step 4: build the prompt ----------

def build_prompt(question, chunks):
    # Put the chunks into one block of text, each with a number and its source
    context_parts = []
    for number, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{number}] (from {chunk['source']}, chunk {chunk['chunk_number']})\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    # The instructions tell the model to use ONLY the chunks. This is the "open book" idea.
    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say: "I don't know based on the documents."

Context:
{context}

Question: {question}
Answer:"""
    # The final prompt that Gemini receives looks like this:
    #   You are a helpful assistant. Answer the question using ONLY the context below.
    #   If the answer is not in the context, say: "I don't know based on the documents."
    #
    #   Context:
    #   [1] (from readme_d1.md, chunk 0)
    #   Day 1: LLM basics ...
    #
    #   [2] (from readme_d2.md, chunk 2)
    #   ...
    #
    #   Question: What did I learn about temperature?
    #   Answer:
    return prompt


# ---------- Step 5: ask Gemini to write the answer ----------

def generate_answer(prompt):
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,        # 0 = most predictable answers (good for facts)
                max_output_tokens=500,  # long enough for a normal answer
            ),
        )
    )
    # `response` has (shortened):
    #   response.text                          -> "Temperature controls how random..."   (the answer)
    #   response.candidates[0].finish_reason   -> STOP (finished normally) or MAX_TOKENS (cut off)
    #   response.usage_metadata                -> prompt_token_count=..., candidates_token_count=...

    # Day 1 lesson: always check why the model stopped
    if response.candidates and "MAX_TOKENS" in str(response.candidates[0].finish_reason):
        print("  Warning: the answer was cut off. Increase max_output_tokens.")

    return (response.text or "").strip()


# ---------- The main loop: ask questions until you type quit ----------

print("RAG v0 is ready. Type a question, or type 'quit' to stop.")
MIN_SIMILARITY = 0.6 # Dervied from calibration.py
while True:
    question = input("\nYour question: ").strip()
    if not question:
        continue  # empty input: ask again
    if question.lower() in ("quit", "exit"):
        break

    # question_vector = embed_question(question)            # question -> numbers
    # chunks = find_relevant_chunks(question_vector)        # numbers -> closest chunks
    # prompt = build_prompt(question, chunks)               # chunks + question -> one prompt
    # answer = generate_answer(prompt)                      # prompt -> answer

    question_vector = embed_question(question)  # question -> numbers
    chunks = find_relevant_chunks(question_vector)  # numbers -> closest chunks

    # `chunks` is sorted best-first, so the first one is our strongest match
    best_similarity = chunks[0]["similarity"]

    # THE GATE: if even the best chunk is a weak match, don't bother the LLM.
    # This is safer (no made-up answers) and cheaper (one API call fewer).
    if best_similarity < MIN_SIMILARITY:
        print("\nANSWER:")
        print("I don't know based on the documents.")
        print(f"(best match scored only {best_similarity:.3f}, below the cut-off of {MIN_SIMILARITY})")
        continue  # skip the rest of the loop and ask for the next question

    prompt = build_prompt(question, chunks)  # chunks + question -> one prompt
    answer = generate_answer(prompt)

    print("\nANSWER:")
    print(answer)

    print("\nBASED ON THESE CHUNKS:")
    for chunk in chunks:
        print(f"  {chunk['similarity']:.3f} | {chunk['source']} #{chunk['chunk_number']}")

