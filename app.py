import streamlit as st
import pandas as pd
import json
import os
from rapidfuzz import fuzz, process
from docx import Document
import PyPDF2
from pptx import Presentation
import io
import chardet
import re  # Added for keyword extraction

# File for persistent knowledge base
KB_FILE = "knowledge_base.json"
DEFAULT_PASSWORD = "admin123"  # Change this in production!


# Load knowledge base
def load_kb():
    if os.path.exists(KB_FILE):
        with open(KB_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


# Save knowledge base
def save_kb(kb):
    with open(KB_FILE, 'w', encoding='utf-8') as f:
        json.dump(kb, f, indent=4, ensure_ascii=False)


# Parse file to extract Q&A
def parse_file(file_content, file_type):
    qa_pairs = []
    if file_type == "csv":
        # Use chardet to detect encoding automatically
        if isinstance(file_content, bytes):
            detected = chardet.detect(file_content)
            encoding = detected["encoding"] if detected["encoding"] else "utf-8"
            try:
                decoded_content = file_content.decode(encoding)
            except UnicodeDecodeError:
                decoded_content = file_content.decode("latin1", errors="ignore")
        else:
            decoded_content = file_content

        df = pd.read_csv(io.StringIO(decoded_content))
        if "question" in df.columns and "answer" in df.columns:
            qa_pairs = [{"question": str(q), "answer": str(a)} for q, a in zip(df["question"], df["answer"]) if
                        str(q).strip()]
    elif file_type == "json":
        data = json.loads(file_content)
        if isinstance(data, list):
            qa_pairs = [{"question": item.get("question", ""), "answer": item.get("answer", "")} for item in data if
                        item.get("question")]
    elif file_type in ["pdf", "docx", "pptx", "txt"]:
        # Extract text
        text = extract_text(file_content, file_type)
        lines = text.split('\n')
        q, a = "", ""
        for line in lines:
            line = line.strip()
            if line.lower().startswith(('q:', 'question:')):
                if q:  # Save previous pair
                    qa_pairs.append({"question": q.strip(), "answer": a.strip()})
                q = line.split(':', 1)[1].strip() if ':' in line else line
                a = ""
            elif line.lower().startswith(('a:', 'answer:')):
                a = line.split(':', 1)[1].strip() if ':' in line else line
            elif q and line and not line.startswith(('q:', 'a:')):
                a += " " + line
        if q:
            qa_pairs.append({"question": q.strip(), "answer": a.strip()})
    return qa_pairs


# Extract text from various file formats
def extract_text(file_content, file_type):
    if file_type == "pdf":
        reader = PyPDF2.PdfReader(io.BytesIO(file_content))
        return " ".join(page.extract_text() for page in reader.pages if page.extract_text())
    elif file_type == "docx":
        doc = Document(io.BytesIO(file_content))
        return " ".join(para.text for para in doc.paragraphs)
    elif file_type == "pptx":
        prs = Presentation(io.BytesIO(file_content))
        return " ".join(shape.text for slide in prs.slides for shape in slide.shapes if hasattr(shape, 'text'))
    elif file_type == "txt":
        try:
            return file_content.decode('utf-8')
        except UnicodeDecodeError:
            return file_content.decode('latin1', errors='ignore')
    return ""


# Enhanced fuzzy matching with keyword support
def get_answer(question, kb, threshold=50):  # Lowered threshold for more flexible matching
    if not kb:
        return "No knowledge yet. Admins need to train me!"

    # Step 1: Direct fuzzy match on questions (original logic, but with token_set_ratio for better keyword handling)
    questions = [item["question"] for item in kb]
    best_match = process.extractOne(question, questions,
                                    scorer=fuzz.token_set_ratio)  # Changed to token_set_ratio for keyword tolerance
    if best_match and best_match[1] >= threshold:
        idx = questions.index(best_match[0])
        return kb[idx]["answer"]

    # Step 2: Keyword-based fuzzy matching (new feature)
    # Extract keywords from user question (simple: split words, remove punctuation, lowercase)
    keywords = re.findall(r'\b\w+\b', question.lower())
    if not keywords:
        return "Sorry, I don't have an answer for that. Ask an admin to train me!"

    # Create searchable strings: Combine question + answer for each pair to match keywords anywhere
    searchable = []
    for item in kb:
        combined = f"{item['question']} {item['answer']}".lower()
        searchable.append((combined, item))  # Tuple: (search_string, original_pair)

    # For each keyword, find best matches across all searchable content
    all_scores = []
    for keyword in keywords:
        matches = process.extract(keyword, [s[0] for s in searchable], scorer=fuzz.partial_ratio, limit=5)
        for match_score, idx in matches:
            if match_score >= threshold:
                pair = searchable[idx][1]
                # Weight by keyword relevance (higher if matches question more)
                q_score = fuzz.partial_ratio(keyword, pair['question'].lower())
                weight = 1.0 if q_score > match_score * 0.8 else 0.7  # Prefer question matches
                all_scores.append((match_score * weight, pair))

    if all_scores:
        # Get the best overall match
        best_score, best_pair = max(all_scores, key=lambda x: x[0])
        if best_score >= threshold:
            return best_pair["answer"]

    # Step 3: Fallback - fuzzy match on combined Q&A (for broader context)
    combined_choices = [f"{item['question']} || {item['answer']}" for item in kb]
    fallback_match = process.extractOne(question, combined_choices, scorer=fuzz.token_sort_ratio)
    if fallback_match and fallback_match[1] >= threshold:
        idx = combined_choices.index(fallback_match[0])
        return kb[idx]["answer"]

    return "Sorry, I don't have an answer for that. Ask an admin to train me!"


# Streamlit App Configuration
st.set_page_config(page_title="Q&A Chatbot", layout="wide")

# Sidebar for portal selection
page = st.sidebar.selectbox("Select Portal", ["User  Portal", "Admin Portal"])

# --------------------- ADMIN PORTAL ---------------------
if page == "Admin Portal":
    st.title("🔐 Admin Portal")
    password = st.text_input("Enter Password", type="password")
    if password == DEFAULT_PASSWORD:
        st.success("Access granted!")

        st.subheader("Train the Bot (Global Knowledge Base)")
        uploaded_file = st.file_uploader("Upload file to train (CSV, JSON, PDF, DOCX, PPTX, TXT)",
                                         type=["csv", "json", "pdf", "docx", "pptx", "txt"])
        if uploaded_file:
            file_type = uploaded_file.name.split('.')[-1].lower()
            raw_bytes = uploaded_file.read()

            if file_type == "csv":
                content = raw_bytes  # handled in parse_file
            else:
                content = raw_bytes

            with st.spinner("Parsing file..."):
                new_qa = parse_file(content, file_type)

            if new_qa:
                kb = load_kb()
                kb.extend(new_qa)
                save_kb(kb)
                st.success(f"✅ Added {len(new_qa)} Q&A pairs to global knowledge base!")
                st.write("**Preview of first 5 entries:**")
                for pair in new_qa[:5]:
                    st.write(f"**Q:** {pair['question'][:100]}... | **A:** {pair['answer'][:100]}...")
            else:
                st.warning("⚠️ No Q&A pairs found. Check your file format or column names ('question', 'answer').")

        if st.button("View Current Knowledge Base"):
            kb = load_kb()
            st.write(f"**Total pairs:** {len(kb)}")
            for pair in kb[:10]:
                st.write(f"**Q:** {pair['question']} | **A:** {pair['answer'][:200]}...")

    else:
        st.error("❌ Incorrect password. Access denied.")
        if st.button("Logout"):
            st.rerun()

# --------------------- USER PORTAL ---------------------
elif page == "User  Portal":
    st.title("👤 User Portal")

    st.subheader("Chat with the Bot")
    user_question = st.text_input("Ask a question:")

    st.subheader("Upload a file for query context (optional)")
    user_uploaded_file = st.file_uploader("Upload file (PDF, DOCX, PPTX, TXT) for this session",
                                          type=["pdf", "docx", "pptx", "txt"])
    user_context = []
    if user_uploaded_file:
        file_type = user_uploaded_file.name.split('.')[-1].lower()
        content = user_uploaded_file.read()
        with st.spinner("Parsing your file..."):
            user_text = extract_text(content, file_type)
            user_qa = parse_file(user_text.encode('utf-8'), file_type)
            user_context = user_qa
        st.success("✅ File loaded for context!")

    if st.button("Send Question") and user_question:
        kb = load_kb()
        combined_kb = kb + user_context
        answer = get_answer(user_question, combined_kb)
        st.write("**Bot:**", answer)

    # Maintain chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_question and st.button("Send"):
        st.session_state.messages.append({"role": "user", "content": user_question})
        kb = load_kb()
        combined_kb = kb + user_context
        bot_response = get_answer(user_question, combined_kb)
        st.session_state.messages.append({"role": "assistant", "content": bot_response})
        st.rerun()
