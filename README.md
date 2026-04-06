# RAG System for Flood Forecasting (Generative AI)

This project implements a modern Retrieval-Augmented Generation (RAG) system using LangChain and OpenAI, applied to hydrology and flood forecasting topics.

It is designed as a proof of concept for combining Natural Language Processing (NLP) and hydrological knowledge to build intelligent systems for document analysis and decision support.

## Use Case

This system can be used to:

- explore flood-related scientific articles
- support hydrological analysis
- assist in early warning system research

## What the project does

This RAG system:

- loads 2 PDF files (scientific articles on flood and hydrology)
- loads 2 TXT files (abstracts from scientific research articles)
- loads 2 raw texts from a Python list (abstracts from scientific research articles)
- splits documents into chunks
- creates embeddings using OpenAI
- stores them in a FAISS vector database
- retrieves relevant context based on user queries
- generates answers using an LLM (GPT model)
- maintains conversation memory across multiple questions

## Key Features

- Modern LangChain pipeline (**not using RetrievalQA**)
- History-aware retriever (question reformulation)
- Conversational memory
- Multi-source document ingestion (PDF + TXT + raw text)
- Transparent source display for retrieved context


## Project structure

```text
rag_homework_package/
│
├── environment.yml
├── .env.example
├── .gitignore
├── README.md
├── rag_app.py
│
├── data/
│   ├── pdf/
│   │   ├── sample1.pdf
│   │   └── sample2.pdf
│   └── text/
│       ├── sample1.txt
│       └── sample2.txt
│
└── results/
```

##  Installation (Recommended: Conda with environment.yml)

### 1. Open Anaconda Prompt

### 2. Navigate to the project folder

cd /d C:\path\to\rag_flood_forecast

### 3. Create the environment

conda env create -f environment.yml

### 4. Activate the environment

conda activate rag_flood_forecat

### 5. Set your API key

### Windows CMD
```bash
set OPENAI_API_KEY=your_key_here
```
### Windows PowerShell
```bash
$env:OPENAI_API_KEY="your_key_here"
```
You can also copy `.env.example` to `.env` and put your key there.

### 6. Add your PDF files

Place your two PDF files here:

```text
data/pdf/sample1.pdf
data/pdf/sample2.pdf
```

### 7. Run the project

```bash
python rag_app.py
```

### 8. This project demonstrates:

1. that the system loads 2 PDFs, 2 TXT files, and 2 raw texts
2. that retrieval works
3. that memory works across multiple questions

Example:
- Q1: What topics are covered in the sources?
- Q2: Which one of those topics is related to weather-runoff forecasting in région Metropolitana of Chile?
- Q3: Summarize that in two sentences.

If Q3 understands "that", your memory is working.

## Notes

- Do not put your OpenAI key directly in the Python code.
- Replace the sample TXT and PDF files with your own files if needed.
- The `results/` folder is included if you want to save outputs later.

## Tech Stack
- Python (core language)
- LangChain (RAG pipeline)
- OpenAI API (LLM + embeddings)
- FAISS (vector database)

## Limitations & Future Work

### Limitations

- **Dependency instability (LangChain)**  
  This project relies on the latest versions of LangChain packages at installation time.  
  Due to the rapid evolution of the library, future updates may introduce breaking changes.

- **Limited dataset size**  
  The system is built using a small number of documents (2 PDFs, 2 text files, and 2 raw texts).  
  This limits the diversity and completeness of the answers.

- **Basic retrieval strategy**  
  The retrieval process uses a standard vector similarity search (FAISS) without advanced techniques such as reranking or hybrid search.

- **No persistent memory**  
  Conversation memory is stored in-memory only and is lost when the application stops.

- **LLM dependency**  
  The quality of answers depends heavily on the OpenAI model used.  
  Different models may produce different results.

---

### Future Work

- **Version control and reproducibility**  
  Fix package versions to ensure long-term reproducibility and stability.

- **Improved retrieval (RAG enhancements)**  
  - Add reranking models (e.g., cross-encoder)  
  - Use hybrid search (BM25 + vector search)

- **Persistent memory**  
  Store conversation history in a database (e.g., Redis, SQLite) instead of in-memory.

- **Domain-specific adaptation**  
  Extend the system to a specific domain (e.g., hydrology, flood forecasting) by adding specialized documents and terminology.

- **User interface**  
  Build an interactive interface using Streamlit or a web framework.

- **Evaluation framework**  
  Implement evaluation metrics (e.g., accuracy, relevance scoring) to assess the quality of answers.

- **Scalability**  
  Replace FAISS with a production-ready vector database (e.g., Pinecone, Weaviate, or Chroma server mode).
