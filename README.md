VIHA SmartGuide is an AI-powered chatbot that combines **CAG (Cache-Augmented Generation)** and **RAG (Retrieval-Augmented Generation)** with modern embedding models to deliver fast, accurate, and cost-efficient responses.

### 🔹 CAG (Cache-Augmented Generation)
The system stores past user queries and answers in a memory layer.  
When a similar query is asked again, it retrieves the response directly without calling the LLM.  
This improves:
- ⚡ Response speed  
- 💰 Cost efficiency (reduces API usage)  
- 🧠 Self-learning capability  

### 🔹 RAG (Retrieval-Augmented Generation)
The chatbot retrieves relevant information from a knowledge base (documents or FAQs) using semantic search powered by embeddings.  
This ensures:
- 📚 Context-aware answers  
- 🎯 Higher accuracy  
- 🔍 Better understanding of user intent  

### 🔹 Embedding Model
We use **Sentence Transformers (`all-MiniLM-L6-v2`)** to convert text into dense vector representations.  
These embeddings are stored and searched using **FAISS**, enabling fast similarity search for both:
- Memory (CAG layer)
- Knowledge base (RAG layer)

### 🔹 LLM Integration
If no relevant answer is found in CAG or RAG layers, the system falls back to a **Groq-powered LLM**, ensuring every query gets a response.

### 🔹 Hybrid Architecture Flow

User Query → Preprocessing →  
1. CAG (Memory Search) →  
2. RAG (Knowledge Retrieval) →  
3. LLM (Fallback) →  
4. Save Response (Self-Learning)

This hybrid approach makes the chatbot:
- 🚀 Fast  
- 📚 Knowledge-driven  
- 🧠 Continuously improving  
- 💡 Cost-optimized  

# 🤖 VIHA SmartGuide AI Chatbot

An intelligent AI-powered chatbot built using **FastAPI**, **Sentence Transformers**, **FAISS**, and **Groq LLM**.

This project uses a **hybrid architecture**:
- 🧠 **CAG (Cache-Augmented Generation)** → Reuses past answers (self-learning)
- 📚 **RAG (Retrieval-Augmented Generation)** → Answers from knowledge base
- 🤖 **LLM (Groq)** → Fallback for unknown queries

---

## 🚀 Features

- ⚡ Fast responses using FAISS vector search
- 🧠 Self-learning memory (stores past Q&A)
- 📚 Knowledge-based answers from documents
- 💰 Reduced token cost (LLM only when needed)
- 🌐 Web-based chatbot UI
- 🔍 Semantic search (not keyword-based)
- 🐳 Docker support

---

## 🏗️ Project Structure
viha-smartguide/
│
├── app.py
├── data/
│ ├── knowledge.txt
│ └── memory.json
│
├── static/
│ ├── index.html
│ └── style.css
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env
└── README.md