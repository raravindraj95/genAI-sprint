from wsgiref.validate import check_input

import chromadb
from google import genai
from pathlib import Path
from pypdf import PdfReader
from google.genai import types
from google.genai.errors import ServerError, ClientError


EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE=500
OVERLAP_SIZE=100
TOP_K=3
DIR = Path("knowledge")

chunks = []

client = genai.Client()
db = chromadb.PersistentClient(path="chromadb")


def load_text(path):
    if path.suffix.lower() == ".pdf":
        return (p for p in PdfReader(str(path)).pages())
    return path.read_text(encoding="utf-8", errors="ignore")

# Chunks the text
def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP_SIZE):
    whole_text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(whole_text):
        chunks.append(whole_text[start:start+size])
        start += size - overlap
    return chunks

# Embed to Chroma ( Vector Database)

def embed_text(chunk):
    try:
        embedding = client.models.embed_content(contents=chunk, model=EMBED_MODEL)
        return [e.values for e in embedding.embeddings]
    except Exception as e:
        print("Caught an error : {}".format(e))

vectors = []
ids = []
docs = []
metas = []

# Load the file
files = [p for p in DIR.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"}]

for file in files:
    # print("FileName: ", file)
    # print(f"Character count : {len(load_text(file))}")
    chunk = chunk_text(load_text(file))
    for i, c in enumerate(chunk):
        # print(f"{file.as_posix()}-{i}")
        ids.append(f"{file.as_posix()}-{i}")
        docs.append(c)
        metas.append({"source": file.name, "chunk": i})

    print(f"File : {file} || chunked to {len(chunk)} pieces")
    # print(type(chunk))
    vectors += embed_text(chunk)

# store in chroma DB
col = db.get_or_create_collection("knowledge", metadata={"hnsw:space": "cosine"})
col.upsert(ids=ids, documents=docs, embeddings=vectors, metadatas=metas)
print("Stored in Chroma:", col.count(), "chunks")


# Question embedding

Question = input("Ask your Question on the file : ")
res = col.query(query_embeddings=embed_text([Question]), n_results=3)
print(res["documents"][0])
print(len(res["documents"][0]))
