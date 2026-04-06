"""
Final Homework - Generative AI
Modern RAG system with:
- 2 PDF files
- 2 TXT files
- 2 raw texts (from a Python list)
- conversation memory
- modern LangChain pipeline (not RetrievalQA)

Run:
    conda activate rag_homework
    python rag_app.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_text_splitters import RecursiveCharacterTextSplitter


# =========================================================
# CONFIGURATION
# =========================================================

PDF_FILES = [
    "data/pdf/sample1.pdf",
    "data/pdf/sample2.pdf",
]

TEXT_FILES = [
    "data/text/sample1.txt",
    "data/text/sample2.txt",
]

RAW_TEXTS = [
    """
    Integrated Markov chains and uncertainty analysis techniques to more accurately forecast floods using satellite signals : 
    Utilizing the readily available, inexpensive, remotely-sensed satellite data products in combination with Markov Chain methods 
    for estimating water levels and discharge anywhere along the vast river networks around the world is one of the most interesting 
    and promising fields in hydrology. This study presents two new extensions of Markov Chain (MC) methods, namely the Online-Markov 
    Chains (O-MC) and Extreme Online-Markov Chains (EO-MC) methods to improve the prediction accuracy. The O-MC method has the advantage
    of the online implementation of the correct variable states, and the EO-MC method has the advantage of online updating the Markov 
    Matrix (MM) along with the online implementation of the correct variable states. The new O-MC and the EO-MC methods were evaluated 
    using short-term satellites signal predictions for six different case study rivers. The Monte Carlo uncertainty analysis was used 
    to measure the reliability of the new MC-based methods. Each model was developed 1000 times to calculate two indices, namely the 
    95 Percent Predicted Uncertainties (95PPU) and average distance factor (d-factor). The performances of MC and two extensions of 
    O-MC and EO-MC were also examined for cases where we lack the training data. The Training Percent (TrPr) of the entire dataset 
    gradually decreased from 90% to 1%, and the performance of the models in producing accurate future signals in the non-observed dataset
    is calculated. The Input Variable Imitation (IVI) problem was considered for the MCbased methods, and the results were compared with 
    the Linear Regression (LR), Multi-Layer Perceptron (MLP), Extreme Learning Machine (ELM), and Radial Basis Function (RBF) regression 
    methods. The results showed that the performance of EO-MC and O-MC are better than the simple MC method. In addition, it is concluded 
    that EOMC and O-MC have very similar performance in the uncertainty analysis and both methods are robust techniques. The main advantage 
    of EO-MC compared with the O-MC method is highlighted when the number of training samples are very low. Finally, considering the IVI 
    problem, the new O-MC and EO-MC methods significantly outperformed the LR, MLP, ELM, and RBF methods.
    """,
    """
    Prediction of Inland ExcessWater Inundations Using Machine Learning Algorithms: Regularly, large parts of the agricultural areas of the 
    Great Hungarian Plain are inundated due to excessive rainfall and insufficient evaporation and infiltration. Climate change is expected 
    to lead to increasingly extreme weather conditions, which may even increase the frequency and extent of these inundations. Shallow “floods”,
    also defined as inland excess water, are phenomena that occur due to a complex set of interrelated factors. Our research presents a workflow 
    based on active and passive satellite data from Sentinel-1 and -2, combined with a large auxiliary data set to detect and predict these 
    floods. The workflow uses convolutional neural networks to classify water bodies based on Sentinel-1 and Sentinel-2 satellite data. The 
    inundation data were complimented with meteorological, soil, land use, and GIS data to form 24 features that were used to train an
    XGBoost model and a deep neural network to predict future inundations, with a daily interval. The best prediction was reached with the 
    XGBoost model, with an overall accuracy of 86%, a Kappa value of 0.71, and an F1 score of 0.86. The SHAP explainable AI method showed 
    that the most important input features were the amount of water detected in the satellite imagery during the week before the forecast and 
    during the period two weeks earlier, the number of water pixels in the surroundings on the day before the forecast, and the potential
    evapotranspiration on the day of the forecast. The resulting inland excess water inundation time series can be used for operational 
    action, planning, and prevention.
    """,
]

LLM_MODEL = "gpt-4.1-mini"
EMBED_MODEL = "text-embedding-3-small"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4


# =========================================================
# ENVIRONMENT
# =========================================================

def validate_environment() -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Add it to your environment or to a .env file."
        )


# =========================================================
# LOAD DOCUMENTS
# =========================================================

def load_pdf_documents(pdf_paths: List[str]) -> List[Document]:
    docs: List[Document] = []

    for pdf_path in pdf_paths:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(
                f"PDF file not found: {pdf_path}\n"
                "Place your two PDF files inside data/pdf/."
            )

        loader = PyPDFLoader(str(path))
        loaded = loader.load()

        for doc in loaded:
            doc.metadata["source_type"] = "pdf"
            doc.metadata["file_name"] = path.name

        docs.extend(loaded)

    return docs


def load_text_documents(text_paths: List[str]) -> List[Document]:
    docs: List[Document] = []

    for text_path in text_paths:
        path = Path(text_path)
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {text_path}")

        loader = TextLoader(str(path), encoding="utf-8")
        loaded = loader.load()

        for doc in loaded:
            doc.metadata["source_type"] = "txt"
            doc.metadata["file_name"] = path.name

        docs.extend(loaded)

    return docs


def load_raw_text_documents(raw_texts: List[str]) -> List[Document]:
    docs: List[Document] = []

    for i, text in enumerate(raw_texts, start=1):
        docs.append(
            Document(
                page_content=text.strip(),
                metadata={
                    "source_type": "raw_text",
                    "file_name": f"raw_text_{i}",
                },
            )
        )

    return docs


def load_all_documents() -> List[Document]:
    pdf_docs = load_pdf_documents(PDF_FILES)
    txt_docs = load_text_documents(TEXT_FILES)
    raw_docs = load_raw_text_documents(RAW_TEXTS)

    all_docs = pdf_docs + txt_docs + raw_docs

    print(f"Loaded {len(pdf_docs)} PDF page-documents")
    print(f"Loaded {len(txt_docs)} TXT documents")
    print(f"Loaded {len(raw_docs)} raw text documents")
    print(f"Total loaded documents: {len(all_docs)}")

    return all_docs


# =========================================================
# SPLIT DOCUMENTS
# =========================================================

def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    return chunks


# =========================================================
# VECTOR STORE
# =========================================================

def build_vectorstore(chunks: List[Document]) -> FAISS:
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


# =========================================================
# BUILD CONVERSATIONAL RAG CHAIN
# =========================================================

def build_conversational_rag_chain(vectorstore: FAISS):
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    contextualize_q_system_prompt = (
        "Given the chat history and the latest user question, "
        "rewrite the latest user question so it is a standalone question. "
        "Do not answer it. If it is already standalone, return it as-is."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm=llm,
        retriever=retriever,
        prompt=contextualize_q_prompt,
    )

    qa_system_prompt = (
        "You are a helpful assistant for a university homework on Generative AI.\n"
        "Answer using the retrieved context when possible.\n"
        "If the answer is not in the retrieved context, say clearly that you do not know.\n"
        "Keep the answer clear and concise.\n\n"
        "Retrieved context:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=qa_prompt,
    )

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        question_answer_chain,
    )

    session_store: Dict[str, BaseChatMessageHistory] = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in session_store:
            session_store[session_id] = InMemoryChatMessageHistory()
        return session_store[session_id]

    conversational_rag = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return conversational_rag


# =========================================================
# HELPERS
# =========================================================

def print_sources(result: dict) -> None:
    context_docs = result.get("context", [])

    if not context_docs:
        print("\nNo source documents were returned.\n")
        return

    print("\n--- SOURCES USED ---")
    for i, doc in enumerate(context_docs, start=1):
        metadata = doc.metadata or {}
        file_name = metadata.get("file_name", "unknown")
        source_type = metadata.get("source_type", "unknown")
        page = metadata.get("page", None)

        page_info = f", page={page}" if page is not None else ""
        snippet = doc.page_content[:180].replace("\n", " ")

        print(f"{i}. [{source_type}] {file_name}{page_info}")
        print(f"   Snippet: {snippet}...")
    print("--------------------\n")


def ask_question(chain, question: str, session_id: str = "demo-session") -> None:
    print(f"\nUSER: {question}")

    result = chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": session_id}},
    )

    print(f"\nASSISTANT: {result['answer']}")
    print_sources(result)


# =========================================================
# MAIN
# =========================================================

def main() -> None:
    validate_environment()

    documents = load_all_documents()
    chunks = split_documents(documents)
    vectorstore = build_vectorstore(chunks)
    rag_chain = build_conversational_rag_chain(vectorstore)

    print("\nRAG system is ready.\n")

    ask_question(
        rag_chain,
        "What topics are covered in the loaded sources?",
        session_id="student-demo",
    )

    ask_question(
        rag_chain,
        "Which one of those topics is related to weather-runoff forecasting in région Metropolitana of Chile?",
        session_id="student-demo",
    )

    ask_question(
        rag_chain,
        "Can you summarize that topic in two sentences?",
        session_id="student-demo",
    )

    print("Type your own questions. Type 'exit' to stop.\n")

    while True:
        user_input = input("Your question: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        ask_question(
            rag_chain,
            user_input,
            session_id="interactive-session",
        )


if __name__ == "__main__":
    main()
