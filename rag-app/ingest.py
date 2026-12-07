import time
from pathlib import Path
import chromadb
from pypdf import PdfReader
from google import genai
from google.genai.errors import ServerError, ClientError

client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"
DOCS_DIR = Path("knowledge")
CHUNK_SIZE = 800   # characters per chunk
OVERLAP = 150      # characters shared between neighbouring chunks
BATCH = 20


def load_text(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    text = " ".join(text.split())  # collapse whitespace
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def embed(texts):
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


files = [p for p in DOCS_DIR.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"}]
if not files:
    raise SystemExit("Put some .txt, .md or .pdf files in the 'knowledge' folder first.")

ids, docs, metas = [], [], []
for f in files:
    chunks = chunk_text(load_text(f))
    print(f"{f.name}: {len(chunks)} chunks")
    for i, c in enumerate(chunks):
        ids.append(f"{f.as_posix()}-{i}")
        docs.append(c)
        metas.append({"source": f.name, "chunk": i})

print(f"\ntotal chunks: {len(docs)}, average size: {sum(map(len, docs)) // len(docs)} chars")

vectors = []
for i in range(0, len(docs), BATCH):
    vectors += embed(docs[i:i + BATCH])
    print(f"  embedded {min(i + BATCH, len(docs))}/{len(docs)}")
    time.sleep(5)  # stay under 15 requests per minute

db = chromadb.PersistentClient(path="chroma_db")
col = db.get_or_create_collection("knowledge", metadata={"hnsw:space": "cosine"})
col.upsert(ids=ids, documents=docs, embeddings=vectors, metadatas=metas)
print("stored in Chroma:", col.count(), "chunks")

# sanity check: does retrieval find something sensible?
question = "What did I learn about temperature?"
res = col.query(query_embeddings=embed([question]), n_results=3)
print(f"\nQUESTION: {question}")
for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    print(f"  {1 - dist:.3f} | {meta['source']} #{meta['chunk']} | {doc[:100]}...")