import streamlit as st
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from groq import Groq
import os, time, hashlib
from dotenv import load_dotenv

import pdfplumber
import docx
import pandas as pd
import sqlite3
import requests
from bs4 import BeautifulSoup

load_dotenv()

PINECONE_API_KEY =  "api_key"
GROQ_API_KEY     = "api_key"

INDEX_NAME    = "enterprise-rag"
EMBED_DIM     = 384
CHUNK_SIZE    = 300
CHUNK_OVERLAP = 50


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    if INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        time.sleep(10)

    return pc.Index(INDEX_NAME)


def load_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text

def load_docx(file):
    d = docx.Document(file)
    return "\n".join(p.text for p in d.paragraphs if p.text.strip())

def load_csv(file):
    df = pd.read_csv(file)
    return "\n".join(
        ", ".join(f"{c}: {v}" for c, v in row.items())
        for _, row in df.iterrows()
    )

def load_txt(file):
    return file.read().decode("utf-8")

def load_sqlite(file):
    conn = sqlite3.connect(":memory:")
    temp = "temp.db"
    with open(temp, "wb") as f:
        f.write(file.read())

    conn = sqlite3.connect(temp)
    rows = []

    for (tname,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ):
        df = pd.read_sql(f"SELECT * FROM {tname}", conn)
        rows.append(f"[Table: {tname}]")
        for _, row in df.iterrows():
            rows.append(", ".join(f"{c}: {v}" for c, v in row.items()))

    conn.close()
    return "\n".join(rows)

def load_web(url):
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n")

def extract_text(file, name):
    ext = name.split(".")[-1].lower()
    return {
        "pdf": load_pdf,
        "docx": load_docx,
        "csv": load_csv,
        "txt": load_txt,
        "db": load_sqlite,
    }.get(ext, lambda x: "")(file)


def chunk_text(text, source, dept, doc_type):
    words = text.split()
    chunks = []
    start = 0
    idx = 0

    while start < len(words):
        piece = " ".join(words[start:start + CHUNK_SIZE])
        uid = hashlib.md5(piece.encode()).hexdigest()[:8]

        chunks.append({
            "id": f"{source}_{idx}_{uid}",
            "text": piece,
            "source": source,
            "dept": dept,
            "type": doc_type
        })

        start += CHUNK_SIZE - CHUNK_OVERLAP
        idx += 1

    return chunks

def upsert_chunks(index, chunks, embedder):
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts).tolist()

    vectors = [
        {
            "id": c["id"],
            "values": e,
            "metadata": c
        }
        for c, e in zip(chunks, embeddings)
    ]

    for i in range(0, len(vectors), 100):
        index.upsert(vectors=vectors[i:i+100])


def retrieve(query, embedder, index, top_k, dept_filter, type_filter):
    q_emb = embedder.encode([query]).tolist()[0]

    filters = {}
    if dept_filter != "All":
        filters["dept"] = {"$eq": dept_filter}
    if type_filter != "All":
        filters["type"] = {"$eq": type_filter}

    res = index.query(
        vector=q_emb,
        top_k=top_k,
        include_metadata=True,
        filter=filters if filters else None
    )

    return [
        {
            "text": m["metadata"].get("text", ""),
            "source": m["metadata"].get("source", "unknown"),
            "dept": m["metadata"].get("dept", "unknown"),
            "type": m["metadata"].get("type", "unknown"),
            "score": round(m["score"], 4)
        }
        for m in res["matches"]
    ]


def generate_answer(query, hits, history):
    context = "\n\n".join(
        f"{h['text']}" for h in hits
    )

    chat_history = "\n".join(
        f"{m['role']}: {m['content']}"
        for m in history[-5:]
    )

    prompt = f"""
You are an enterprise knowledge assistant.

Use ONLY the provided context.
If answer not found, say clearly.

Chat History:
{chat_history}

Context:
{context}

Question:
{query}

Answer:
"""

    client = Groq(api_key=GROQ_API_KEY)

    res = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=800
    )

    return res.choices[0].message.content


def main():
    st.set_page_config(page_title="Enterprise Chatbot", layout="wide")
    st.title(" Enterprise Knowledge Chatbot")

    embedder = load_embedder()
    index = get_pinecone_index()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.header(" Upload")

        dept = st.selectbox("Department",
                            ["HR","Finance","Engineering","Legal","Operations"])

        doc_type = st.selectbox("Type",
                                ["PDF","DOCX","CSV","TXT","DB"])

        files = st.file_uploader("Upload files", accept_multiple_files=True)

        if st.button("Index"):
            all_chunks = []

            for f in files or []:
                text = extract_text(f, f.name)
                chunks = chunk_text(text, f.name, dept, doc_type)
                all_chunks.extend(chunks)

            if all_chunks:
                upsert_chunks(index, all_chunks, embedder)
                st.success("Indexed!")

        st.divider()

        dept_filter = st.selectbox("Dept filter",
                                  ["All","HR","Finance","Engineering","Legal","Operations"])
        type_filter = st.selectbox("Type filter",
                                  ["All","PDF","DOCX","CSV","TXT","DB"])
        top_k = st.slider("Top-K", 1, 8, 4)

    # Chat UI
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    query = st.chat_input("Ask your question...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                hits = retrieve(query, embedder, index,
                                top_k, dept_filter, type_filter)

                if not hits:
                    answer = "No relevant documents found."
                else:
                    answer = generate_answer(
                        query, hits, st.session_state.messages
                    )

                st.markdown(answer)

                with st.expander("Sources"):
                    for h in hits:
                        st.markdown(f"📄 {h['source']} ({h['dept']})")
                        st.caption(h["text"][:200] + "...")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

if __name__ == "__main__":
    main()