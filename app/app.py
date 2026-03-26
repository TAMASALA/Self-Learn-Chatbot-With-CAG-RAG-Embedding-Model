import os
import json
import nltk
import numpy as np
import faiss
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from nltk.corpus import wordnet, stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sentence_transformers import SentenceTransformer
from groq import Groq
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

# --------------------
# ENV
# --------------------
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --------------------
# FASTAPI
# --------------------
app = FastAPI(title="VIHA AI Chatbot")

class ChatRequest(BaseModel):
    message: str

# --------------------
# NLTK SETUP
# --------------------
NLTK_RESOURCES = ["punkt", "punkt_tab", "stopwords", "wordnet"]

for resource in NLTK_RESOURCES:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# --------------------
# PREPROCESS
# --------------------
def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    return " ".join(lemmatizer.lemmatize(t) for t in tokens)

# --------------------
# SYNONYMS
# --------------------
def expand_with_synonyms(text):
    words = text.split()
    expanded = set(words)

    for word in words:
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                expanded.add(lemma.name().replace("_", " "))

    return " ".join(expanded)

# --------------------
# FAQ DATA (RAG BASE)
# --------------------
faq = {
    "what courses are you offering": "We provide training across multiple programming languages and technologies.",
    "machine learning course fee": "Machine Learning course fee is ₹30,000.",
    "where is institute located": "We are located in Madhapur, Hyderabad.",
    "do you provide placement": "Yes, placement assistance is provided.",
    "i want learn machine learning": "We have a comprehensive ML course from basics to advanced. Want to know the course structure?",
    "what about libraries for machine learning": "We cover Pandas, NumPy, Scikit-learn, TensorFlow.",
    "what kind of projects will we work on": "Projects include predictive modeling, NLP, and image recognition.",
    "are you providing certification about this course": "Yes, certification is provided.",
    "what is the duration of this course": "Course duration is 5 months.",
    "what is the mode of learning": "Online classes are available.",
    "should i pay the fee in installments": "Yes, 2 installments allowed.",
    "class timings": "Classes twice a week, 2 hours each.",
    "do you offer online classes": "Yes.",
    "is there a weekend batch": "Yes.",
    "what is the batch size": "20-25 students.",
    "what tools will we use": "Python, TensorFlow, Scikit-learn, AWS.",
    "do you provide certification": "Yes.",
    "do you help with placements": "Yes with resume support.",
    "what are the prerequisites": "Basic programming helps but not mandatory.",
    "do you provide study material": "Yes with recordings.",
    "can i join without any background": "Yes.",
    "do you offer demo classes": "Yes free demo.",
    "what is your contact number": "Call +91-77414787873"
}

questions = list(faq.keys())
answers = list(faq.values())

# --------------------
# EMBEDDING MODEL
# --------------------
model = SentenceTransformer("all-MiniLM-L6-v2", cache_folder="/app/models")

# --------------------
# FAQ FAISS INDEX (RAG)
# --------------------
question_embeddings = model.encode(questions)
faq_index = faiss.IndexFlatL2(question_embeddings.shape[1])
faq_index.add(np.array(question_embeddings))

# --------------------
# MEMORY (CAG)
# --------------------
MEMORY_FILE = "memory.json"

def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)

def save_memory(data):
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=2)

memory_data = load_memory()

def build_memory_index():
    if not memory_data:
        return None, [], []

    qs = [m["q"] for m in memory_data]
    ans = [m["a"] for m in memory_data]

    emb = model.encode(qs)
    idx = faiss.IndexFlatL2(emb.shape[1])
    idx.add(np.array(emb))

    return idx, qs, ans

memory_index, memory_qs, memory_ans = build_memory_index()

# --------------------
# SEARCH FUNCTIONS
# --------------------
def rag_search(query):
    emb = model.encode([query])
    D, I = faq_index.search(np.array(emb), 1)
    confidence = float(1 / (1 + D[0][0]))
    return answers[I[0][0]], confidence

def search_memory(query):
    global memory_index, memory_ans

    if memory_index is None:
        return None, 0

    emb = model.encode([query])
    D, I = memory_index.search(np.array(emb), 1)

    confidence = float(1 / (1 + D[0][0]))

    if confidence >= 0.80:
        return memory_ans[I[0][0]], confidence

    return None, confidence

# --------------------
# LLM
# --------------------
def llm_answer(prompt):
    res = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You are an institute assistant chatbot."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.6,
        max_tokens=300
    )
    return res.choices[0].message.content.strip()

# --------------------
# SAVE SELF LEARNING
# --------------------
def save_new_knowledge(q, a):
    global memory_data, memory_index, memory_qs, memory_ans

    for item in memory_data:
        if item["q"] == q:
            return

    memory_data.append({"q": q, "a": a})
    save_memory(memory_data)

    memory_index, memory_qs, memory_ans = build_memory_index()

# --------------------
# CHAT ENDPOINT
# --------------------
@app.post("/chat")
def chat(req: ChatRequest):
    raw = req.message
    clean = preprocess(raw)
    expanded = expand_with_synonyms(clean)

    # 1️⃣ MEMORY (CAG)
    mem_answer, mem_conf = search_memory(expanded)
    if mem_answer:
        return {
            "reply": mem_answer,
            "confidence": round(mem_conf, 2),
            "source": "CAG"
        }

    # 2️⃣ RAG
    rag_answer, confidence = rag_search(expanded)
    if confidence >= 0.55:
        return {
            "reply": rag_answer,
            "confidence": round(confidence, 2),
            "source": "RAG"
        }

    # 3️⃣ LLM
    llm_resp = llm_answer(raw)

    # SAVE (SELF LEARNING)
    if len(llm_resp) > 20:
        save_new_knowledge(clean, llm_resp)

    return {
        "reply": llm_resp,
        "confidence": round(confidence, 2),
        "source": "LLM"
    }

# --------------------
# STATIC UI
# --------------------
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

# --------------------
# ROOT
# --------------------
@app.get("/health")
def root():
    return {"message": "Server running 🚀"}