Day 3: Embeddings, semantic search and Docker

What I built

cosine_practice.py: cosine similarity by hand with toy vectors
semantic_search.py: embeds 20 sentences with Gemini, stores them in Chroma, searches by meaning
Dockerfile, requirements.txt, .dockerignore: containerised Triage API
rag-app/ingest.py: ingestion pipeline for Project 3 (load, chunk, embed, store)

Cosine similarity by hand

Pair	Score
cat vs kitten	0.996
car vs truck	0.993
cat vs truck	0.328
cat vs car	0.214

Cosine similarity compares direction, not length, and it is symmetric.

Semantic search (20 sentences, 3072 numbers per embedding)

Query	Top result	Score
money back	refund for annual plan	0.653
app keeps freezing	app crashes in settings	0.678
forgot my credentials	reset my password	0.686
cooking pasta	tomato pasta recipe	0.686
who won the game	India won the cricket match	0.666
feeling sick	fever advice	0.603
investing my savings	mutual funds	0.625
quantum physics lecture notes	(nothing relevant exists)	0.529

Findings

The right sentence was found for all 7 real queries, including cases with no shared words ("forgot my credentials" found "reset my password"). Keyword search would have missed these.
Vector search always returns something. The irrelevant query still returned results with a score (0.529) not far below my weakest real query (0.603). A real system needs a similarity threshold tuned on a test set.
Real embedding scores for unrelated text sit around 0.5, so scores must be compared relatively, not read as percentages.
When I embedded a list of 20 sentences with gemini-embedding-2, I got back 1 embedding. Chroma refused the mismatch. I switched to gemini-embedding-001, which returned one embedding per text, and I added a length check so this can never fail silently.

Docker

docker build -t triage-api-v2 .
docker run --rm -p 8000:8000 -e GEMINI_API_KEY triage-api-v2

The container served /docs and answered POST /triage with 200 OK, including the call to Gemini. The API key is passed at run time with -e and is never baked into the image. Image size: TODO.

RAG ingestion pipeline (in progress)

Loads .txt, .md and .pdf files, splits them into overlapping chunks (800 characters, 150 overlap), embeds them in batches, and stores them in a persistent Chroma collection. Results: TODO (chunks per file, average chunk size, sanity-query result).
