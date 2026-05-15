import streamlit as st
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from groq import Groq
import os, time, hashlib
from pathlib import Path
from dotenv import load_dotenv


import pdfplumber
import docx
import pandas as pd
import sqlite3
import requests
from bs4 import BeautifulSoup

load_dotenv()

PINECONE_API_KEY = "api"
GROQ_API_KEY     = "api"
INDEX_NAME       = "company-docs-rag"
EMBED_DIM        = 384        # all-MiniLM-L6-v2
CHUNK_SIZE       = 300        # words per chunk
CHUNK_OVERLAP    = 50         # word overlap between chunks



@st.cache_resource
def load_embedder():
    """CPU-friendly 90 MB model — no GPU needed."""
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_pinecone_index():
    """Create or reuse the Pinecone serverless index."""
    pc       = Pinecone(api_key=PINECONE_API_KEY)
    existing = [i["name"] for i in pc.list_indexes()]

    
    if INDEX_NAME in existing:
        info = pc.describe_index(INDEX_NAME)
        if info.dimension != EMBED_DIM:
            pc.delete_index(INDEX_NAME)
            time.sleep(5)
            existing = []

    # Create fresh index if needed
    if INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        time.sleep(10)   # wait for index to be ready

    return pc.Index(INDEX_NAME)


def load_pdf(file) -> str:
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text

def load_docx(file) -> str:
    d = docx.Document(file)
    return "\n".join(p.text for p in d.paragraphs if p.text.strip())

def load_csv(file) -> str:
    df   = pd.read_csv(file)
    rows = []
    for _, row in df.iterrows():
        rows.append(", ".join(f"{c}: {v}" for c, v in row.items()))
    return "\n".join(rows)

def load_txt(file) -> str:
    return file.read().decode("utf-8")

def load_sqlite(file) -> str:
    tmp = Path("/tmp/uploaded.db")
    tmp.write_bytes(file.read())
    conn = sqlite3.connect(tmp)
    rows = []
    for (tname,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall():
        df = pd.read_sql(f"SELECT * FROM {tname}", conn)
        rows.append(f"[Table: {tname}]")
        for _, row in df.iterrows():
            rows.append(", ".join(f"{c}: {v}" for c, v in row.items()))
    conn.close()
    return "\n".join(rows)

def load_web(url: str) -> str:
    resp = requests.get(url, timeout=10)
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)

def extract_text(file, filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1]
    loaders = {
        "pdf":  load_pdf,
        "docx": load_docx,
        "csv":  load_csv,
        "txt":  load_txt,
        "db":   load_sqlite,
    }
    loader = loaders.get(ext)
    return loader(file) if loader else ""


def chunk_text(text: str, source: str, dept: str, doc_type: str) -> list[dict]:
    words  = text.split()
    chunks = []
    idx    = 0
    start  = 0
    while start < len(words):
        end   = min(start + CHUNK_SIZE, len(words))
        piece = " ".join(words[start:end])
        uid   = hashlib.md5(piece.encode()).hexdigest()[:10]
        chunks.append({
            "id":       f"{source}_{idx}_{uid}",
            "text":     piece,
            "source":   source,
            "dept":     dept,
            "type":     doc_type,
            "chunk_no": idx,
        })
        idx   += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks



def upsert_chunks(index, chunks: list[dict], embedder):
    texts  = [c["text"] for c in chunks]
    embeds = embedder.encode(
        texts, batch_size=32, show_progress_bar=False
    ).tolist()

    vectors = []
    for chunk, emb in zip(chunks, embeds):
        vectors.append({
            "id":     chunk["id"],
            "values": emb,
            "metadata": {
                "text":   chunk["text"],
                "source": chunk["source"],
                "dept":   chunk["dept"],
                "type":   chunk["type"],
            },
        })

    # Pinecone upsert in batches of 100
    for i in range(0, len(vectors), 100):
        index.upsert(vectors=vectors[i:i + 100])



def retrieve(query: str, embedder, index,
             top_k: int = 4,
             dept_filter: str = None,
             type_filter: str = None) -> list[dict]:

    q_emb = embedder.encode([query]).tolist()[0]

    
    filters = {}
    if dept_filter and dept_filter != "All":
        filters["dept"] = {"$eq": dept_filter}
    if type_filter and type_filter != "All":
        filters["type"] = {"$eq": type_filter}

    kwargs = dict(
        vector=q_emb,
        top_k=top_k,
        include_metadata=True,
    )
    if filters:
        kwargs["filter"] = filters

    results = index.query(**kwargs)

    return [
        {
            "text":   m["metadata"].get("text", ""),
            "source": m["metadata"].get("source", "unknown"),
            "dept":   m["metadata"].get("dept", "unknown"),   
            "type":   m["metadata"].get("type", "unknown"),   
            "score":  round(m["score"], 4),
        }
        for m in results["matches"]
    ]



def generate_answer(query: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i+1}] Source: {h['source']} | Dept: {h['dept']} | Score: {h['score']}\n{h['text']}"
        for i, h in enumerate(hits)
    )
    prompt = f"""You are a helpful company assistant.
Answer the question using ONLY the context below.
Always mention which document(s) you used.
If the context is not enough, say so clearly.

Context:
{context}

Question: {query}

Answer:"""

    client   = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",   # free, fast
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0.2,          # low = more factual
    )
    return response.choices[0].message.content



def main():
    st.set_page_config(
        page_title="Company Docs RAG",
        page_icon="",
        layout="wide",
    )

    st.title(" Chat with Company Documents")
    st.caption(
        "sentence-transformers + Pinecone + Groq "
        
    )

    embedder = load_embedder()
    index    = get_pinecone_index()

    
    with st.sidebar:
        st.header(" Upload Documents")

        dept = st.selectbox(
            "Department",
            ["HR", "Finance", "Engineering", "Legal", "Operations"],
        )
        doc_type = st.selectbox(
            "File type", ["PDF", "DOCX", "CSV", "TXT", "DB"]
        )

        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "csv", "txt", "db"],
            accept_multiple_files=True,
        )
        web_url = st.text_input("Or paste a web page URL")

        if st.button(" Index documents"):
            all_chunks = []

            for f in (uploaded_files or []):
                with st.spinner(f"Loading {f.name}…"):
                    text = extract_text(f, f.name)
                    if text.strip():
                        chunks = chunk_text(text, f.name, dept, doc_type)
                        all_chunks.extend(chunks)
                        st.write(f"{f.name} — {len(chunks)} chunks")
                    else:
                        st.warning(f" No text extracted from {f.name}")

            if web_url.strip():
                with st.spinner("Fetching web page…"):
                    try:
                        text   = load_web(web_url)
                        chunks = chunk_text(text, web_url, dept, "WEB")
                        all_chunks.extend(chunks)
                        st.write(f" Web page — {len(chunks)} chunks")
                    except Exception as e:
                        st.error(f"Failed: {e}")

            if all_chunks:
                with st.spinner(f"Embedding & uploading {len(all_chunks)} chunks to Pinecone…"):
                    upsert_chunks(index, all_chunks, embedder)
                st.success(f"{len(all_chunks)} chunks indexed in Pinecone!")

        st.divider()
        st.header(" Retrieval Filters")

        dept_filter = st.selectbox(
            "Filter by dept",
            ["All", "HR", "Finance", "Engineering", "Legal", "Operations"],
        )
        type_filter = st.selectbox(
            "Filter by type",
            ["All", "PDF", "DOCX", "CSV", "TXT", "DB", "WEB"],
        )
        top_k = st.slider("Top-K chunks to retrieve", 1, 8, 4)

        st.divider()

        # Show Pinecone index stats
        try:
            stats = index.describe_index_stats()
            st.metric("Vectors in Pinecone", stats["total_vector_count"])
        except Exception:
            pass

        if st.button(" Clear chat history"):
            st.session_state.messages = []

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render past messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(" Retrieved chunks from Pinecone"):
                    for h in msg["sources"]:
                        st.markdown(
                            f"**{h['source']}** &nbsp;|&nbsp; "
                            f"{h['dept']} · {h['type']} &nbsp;|&nbsp; "
                            f"score `{h['score']}`"
                        )
                        st.caption(h["text"][:300] + "…")

    query = st.chat_input("Ask anything about your company documents…")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Searching Pinecone + generating answer…"):

                hits = retrieve(
                    query, embedder, index,
                    top_k, dept_filter, type_filter,
                )

                if not hits:
                    answer = (
                        " No relevant chunks found. "
                        "Upload documents first or adjust your filters."
                    )
                    st.markdown(answer)
                    hits = []
                else:
                    answer = generate_answer(query, hits)
                    st.markdown(answer)
                    with st.expander(" Retrieved chunks from Pinecone"):
                        for h in hits:
                            st.markdown(
                                f"**{h['source']}** &nbsp;|&nbsp; "
                                f"{h['dept']} · {h['type']} &nbsp;|&nbsp; "
                                f"score `{h['score']}`"
                            )
                            st.caption(h["text"][:300] + "…")

        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "sources": hits,
        })

if __name__ == "__main__":
    main()
