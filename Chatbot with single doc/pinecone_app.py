import streamlit as st
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import os
import time
from dotenv import load_dotenv


load_dotenv()

PINECONE_API_KEY = "api"
INDEX_NAME = "semantic-search-index"
EMBEDDING_DIM = 384  # for all-MiniLM-L6-v2


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(texts, model):
    return model.encode(texts).tolist()

def load_documents_from_file(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    documents = []
    for i in range(0, len(lines) - 1, 2):
        documents.append(lines[i] + " " + lines[i + 1])

    return documents


def create_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing_indexes = [index["name"] for index in pc.list_indexes()]

    
    if INDEX_NAME in existing_indexes:
        index_info = pc.describe_index(INDEX_NAME)

        # If dimension mismatch → delete
        if index_info.dimension != EMBEDDING_DIM:
            pc.delete_index(INDEX_NAME)
            time.sleep(5)

    
    if INDEX_NAME not in [index["name"] for index in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        time.sleep(10)

    return pc.Index(INDEX_NAME)

def upload_documents(index, documents, model):
    embeddings = generate_embeddings(documents, model)

    vectors = []
    for i, (doc, emb) in enumerate(zip(documents, embeddings)):
        vectors.append({
            "id": str(i),
            "values": emb,
            "metadata": {"text": doc}
        })

    index.upsert(vectors=vectors)

def retrieve(query, model, index, top_k=2):
    query_embedding = generate_embeddings([query], model)[0]

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    output = []
    for match in results["matches"]:
        output.append((match["metadata"]["text"], match["score"]))

    return output


def main():
    st.title("Semantic Search Pinecone")

    st.write("Upload a .txt file with Q&A pairs (each question followed by its answer).")

    uploaded_file = st.file_uploader("Upload your text file", type="txt")

    if uploaded_file:
        filepath = "uploaded_documents.txt"

        with open(filepath, "wb") as f:
            f.write(uploaded_file.getvalue())

        model = load_model()

        # Debug: show embedding size
        st.write(f"Embedding dimension: {len(model.encode('test'))}")

        documents = load_documents_from_file(filepath)
        index = create_pinecone_index()

        
        if "uploaded" not in st.session_state:
            upload_documents(index, documents, model)
            st.session_state.uploaded = True
            st.success("Documents uploaded successfully!")

        query = st.text_input("Enter your search query:")

        if query:
            results = retrieve(query, model, index)

            st.subheader("Results:")
            for doc, score in results:
                st.write(f"Score: {score:.4f}")
                st.write(doc)
                st.write("---")

if __name__ == "__main__":
    main()