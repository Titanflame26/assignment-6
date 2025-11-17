import streamlit as st
import requests
import json
import os

# -----------------------------
# Configuration
# -----------------------------
API_BASE_URL = "http://backend:8000"

st.set_page_config(page_title="📘 RAG Document QA", layout="wide")

st.title("🧠 RAG Document QA System")
st.caption("Interact with your FastAPI + FAISS + OpenAI + Ollama pipeline")

# -----------------------------
# Helper Functions
# -----------------------------
def upload_file(file):
    """Upload file to FastAPI /upload endpoint"""
    files = {"file": (file.name, file.getvalue(), file.type)}
    resp = requests.post(f"{API_BASE_URL}/upload", files=files)
    if resp.status_code == 200:
        return resp.json()
    else:
        st.error(f"Upload failed: {resp.text}")
        return None


def query_backend(question, top_k=4):
    """Send query to FastAPI /query endpoint"""
    params = {"question": question, "top_k": top_k}
    resp = requests.post(f"{API_BASE_URL}/query", params=params)
    if resp.status_code == 200:
        return resp.json()
    else:
        st.error(f"Query failed: {resp.text}")
        return None


def list_documents():
    """List documents from FastAPI /documents endpoint"""
    resp = requests.get(f"{API_BASE_URL}/documents")
    if resp.status_code == 200:
        return resp.json()
    else:
        st.error(f"Could not retrieve documents: {resp.text}")
        return {"documents": []}


def delete_document(doc_id):
    """Delete a document via FastAPI /documents/{doc_id}"""
    resp = requests.delete(f"{API_BASE_URL}/documents/{doc_id}")
    if resp.status_code == 200:
        return resp.json()
    else:
        st.error(f"Deletion failed: {resp.text}")
        return None


# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("⚙️ Controls")

action = st.sidebar.radio(
    "Choose an action:",
    ["📤 Upload Document", "❓ Ask a Question", "📄 Manage Documents"],
)

st.sidebar.divider()
st.sidebar.caption("Developed using FastAPI + Streamlit")

# -----------------------------
# Upload Document
# -----------------------------
if action == "📤 Upload Document":
    st.subheader("📤 Upload a Document for Indexing")
    uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
    if uploaded_file is not None:
        if st.button("Upload and Process"):
            with st.spinner("Uploading and processing document..."):
                response = upload_file(uploaded_file)
                if response:
                    st.success("✅ Document processed successfully!")
                    st.json(response)

# -----------------------------
# Ask a Question
# -----------------------------
elif action == "❓ Ask a Question":
    st.subheader("💬 Ask a Question About Your Documents")
    question = st.text_area("Enter your question", placeholder="e.g., What projects did I work on?")
    top_k = st.slider("Top K Chunks to Retrieve", 1, 10, 4)

    if st.button("Ask"):
        if question.strip() == "":
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving context and generating answer..."):
                result = query_backend(question, top_k)
                if result:
                    st.markdown("### 🧩 **Answer:**")
                    st.success(result["answer"])

                    st.markdown("### 📚 Retrieved Chunks:")
                    for idx, r in enumerate(result["results"], 1):
                        with st.expander(f"Chunk {idx} (doc_id={r['doc_id']})"):
                            st.write(r["text"])
                            st.caption(f"Distance: {r['distance']:.4f} | Source: {r['source']}")

# -----------------------------
# Manage Documents
# -----------------------------
elif action == "📄 Manage Documents":
    st.subheader("📄 Indexed Documents")
    docs_data = list_documents()

    if not docs_data["documents"]:
        st.info("No documents indexed yet. Upload one first.")
    else:
        for doc in docs_data["documents"]:
            col1, col2, col3 = st.columns([4, 3, 2])
            with col1:
                st.write(f"📘 **{doc['source']}**")
            with col2:
                st.caption(f"Chunks: {doc['chunks']}")
            with col3:
                if st.button(f"🗑️ Delete {doc['doc_id']}", key=doc["doc_id"]):
                    with st.spinner("Deleting document..."):
                        res = delete_document(doc["doc_id"])
                        if res:
                            st.success(res["message"])
                            st.experimental_rerun()
