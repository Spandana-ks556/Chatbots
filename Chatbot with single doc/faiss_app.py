

import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import tempfile
from pathlib import Path

st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="",
    layout="wide"
)


st.markdown("""
<style>
.main {
    background-color: #0f172a;
    color: white;
}

.stTextInput > div > div > input {
    background-color: #1e293b;
    color: white;
    border-radius: 10px;
}

.stFileUploader {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 12px;
}

.result-box {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 15px;
    border: 1px solid #334155;
}

.score {
    color: #38bdf8;
    font-size: 18px;
    font-weight: bold;
}

.title-style {
    text-align: center;
    color: #38bdf8;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    margin-bottom: 30px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(texts, model):
    return model.encode(texts)

def load_documents_from_file(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    documents = []

    
    for i in range(0, len(lines), 2):
        question = lines[i]

        answer = lines[i + 1] if i + 1 < len(lines) else ""

        documents.append(f"Q: {question}\nA: {answer}")

    return documents

def create_faiss_index(documents, model):
    document_embeddings = generate_embeddings(documents, model)

    document_embeddings = np.array(document_embeddings).astype("float32")

    dimension = document_embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(document_embeddings)

    return index

def retrieve(query, model, index, documents, top_k=3):
    query_embedding = generate_embeddings([query], model)

    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for idx, doc_index in enumerate(indices[0]):
        results.append(
            {
                "document": documents[doc_index],
                "score": float(distances[0][idx])
            }
        )

    return results


def main():

    # Header
    st.markdown(
        '<div class="title-style"> Semantic Search Engine</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Sentence Transformers + FAISS + Streamlit</div>',
        unsafe_allow_html=True
    )

 
    st.sidebar.title(" Settings")
    top_k = st.sidebar.slider(
        "Number of Results",
        min_value=1,
        max_value=10,
        value=3
    )

    # File Upload
    uploaded_file = st.file_uploader(
        " Upload a TXT file containing Q&A pairs",
        type=["txt"]
    )

    if uploaded_file is not None:

        # Save uploaded file temporarily
        temp_dir = tempfile.gettempdir()
        filepath = Path(temp_dir) / uploaded_file.name

        with open(filepath, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Load model
        with st.spinner("Loading Sentence Transformer model..."):
            model = load_model()

        # Load documents
        documents = load_documents_from_file(filepath)

        st.success(f" Loaded {len(documents)} documents successfully!")

        # Create index
        with st.spinner("Creating FAISS index..."):
            index = create_faiss_index(documents, model)

        # Search input
        query = st.text_input(
            " Enter your search query",
            placeholder="Example: What is machine learning?"
        )

     
        if query:

            with st.spinner("Searching..."):
                results = retrieve(
                    query,
                    model,
                    index,
                    documents,
                    top_k=top_k
                )

            st.markdown(" Search Results")

            for result in results:

                st.markdown(
                    f"""
                    <div class="result-box">
                        <div class="score">
                            Similarity Score: {result['score']:.4f}
                        </div>
                        <br>
                        <div style="white-space: pre-wrap;">
                            {result['document']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    else:
        st.info(" Please upload a .txt file to begin.")



if __name__ == "__main__":
    main()