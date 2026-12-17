from typing import TypedDict

import streamlit as st
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------- 1. State: jo data ek node se doosre node tak jata hai ----------
class StudyState(TypedDict):
    task: str          # "sawal" ya "quiz"
    question: str      # user ka sawal ya quiz ka topic
    chunks: list       # PDF ke chhote tukre
    context: str       # sawal se milte julte tukre
    answer: str        # AI ka output


@st.cache_resource
def get_llm():
    return ChatGroq(api_key=st.secrets["GROQ_API_KEY"], model="openai/gpt-oss-20b")


# ---------- 2. PDF ko parhna aur tukron mein baantna ----------
def read_pdf(file, size=1200, overlap=200):
    text = "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    text = text.strip()
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]


# ---------- 3. Nodes ----------
def retrieve(state: StudyState):
    # Roman Urdu sawal ko English keywords mein badlo taake English PDF se match ho
    keywords = get_llm().invoke(
        "Give only English search keywords for this query: " + state["question"]
    ).content
    query = state["question"] + " " + keywords

    chunks = state["chunks"]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(chunks + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1])[0]
    best = scores.argsort()[::-1][:4]                  # sab se milte julte 4 tukre
    context = "\n---\n".join(chunks[i] for i in best if scores[i] > 0)
    return {"context": context}


def answer_question(state: StudyState):
    prompt = f"""Answer in Roman Urdu using only the notes below.
If the notes do not contain the answer, say so.

Notes:
{state['context']}

Question: {state['question']}"""
    return {"answer": get_llm().invoke(prompt).content}


def make_quiz(state: StudyState):
    prompt = f"""Make 5 MCQs from the notes below about: {state['question']}.
Write in simple English. Put the answer key at the end.

Notes:
{state['context']}"""
    return {"answer": get_llm().invoke(prompt).content}


def not_found(state: StudyState):
    return {"answer": "PDF mein is se milta julta kuch nahi mila. Doosre alfaaz try karein."}


# ---------- 4. Conditional edge: agla node kaunsa ho ----------
def route(state: StudyState):
    if not state["context"]:
        return "not_found"
    return "make_quiz" if state["task"] == "quiz" else "answer_question"


# ---------- 5. Graph ----------
def build_graph():
    graph = StateGraph(StudyState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer_question", answer_question)
    graph.add_node("make_quiz", make_quiz)
    graph.add_node("not_found", not_found)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route,
                                ["answer_question", "make_quiz", "not_found"])
    graph.add_edge("answer_question", END)
    graph.add_edge("make_quiz", END)
    graph.add_edge("not_found", END)
    return graph.compile()


# ---------- 6. Screen (UI) ----------
def main():
    st.title("PDF Study Assistant")
    file = st.file_uploader("Apne notes ki PDF upload karein", type="pdf")
    if not file:
        st.info("Shuru karne ke liye PDF upload karein.")
        return

    chunks = read_pdf(file)
    if not chunks:
        st.error("Is PDF se text nahi nikla. Shayad yeh scanned images hain.")
        return

    mode = st.radio("Kya karna hai?", ["Sawal poochna", "Quiz banana"], horizontal=True)
    question = st.text_input("Sawal ya topic likhein")

    if st.button("Chalao") and question.strip():
        with st.spinner("Soch raha hoon..."):
            result = build_graph().invoke({
                "task": "quiz" if mode == "Quiz banana" else "sawal",
                "question": question,
                "chunks": chunks,
                "context": "",
                "answer": "",
            })
        st.markdown(result["answer"])


if __name__ == "__main__":
    main()
