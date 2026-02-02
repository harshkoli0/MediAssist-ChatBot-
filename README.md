# 🩺 MediAssist – Medical Information Chatbot

MediAssist is an interactive medical information chatbot built using **Retrieval-Augmented Generation (RAG)**.  
It answers patient-style medical queries strictly based on uploaded PDF documents while avoiding diagnosis and medical advice.

---

## 🚀 Features
- Medical-safe chatbot (no diagnosis or prescriptions)
- Answers grounded only in PDF documents
- Supports follow-up questions using conversation history
- Fast semantic search using FAISS
- Interactive chat interface built with Streamlit

---

## 🧠 Tech Stack
- Python
- LangChain
- FAISS (Vector Database)
- HuggingFace Embeddings
- LLaMA 3.1 (Groq)
- Streamlit

---

## 🏗 Architecture
1. Load medical PDF documents
2. Split text into chunks
3. Generate embeddings using HuggingFace
4. Store vectors in FAISS
5. Retrieve relevant context for user queries
6. Generate safe, document-based responses using LLaMA 3.1

---


# Run the Streamlit app
streamlit run app.py
