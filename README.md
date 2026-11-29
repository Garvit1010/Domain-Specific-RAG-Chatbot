# Domain-Specific RAG Chatbot for PDF Question Answering

A Retrieval-Augmented Generation (RAG) Streamlit application that ingests multi-page PDF documents, splits text into overlapping chunks with page metadata, generates embeddings (`all-MiniLM-L6-v2`), indexes vectors in **FAISS**, and answers user questions strictly from retrieved context with exact source and page citations.

![System Architecture](assets/architecture_diagram.svg)

## Project Structure
```text
domain_rag_chatbot/
├── app.py                        # Streamlit upload & chat dashboard
├── rag_pipeline.py               # End-to-end RAG ingestion, retrieval & grounded QA
├── document_loader.py            # PDF validation & page-level pypdf extractor
├── vector_store.py               # Overlapping chunker, embeddings & FAISS index
├── prompt.py                     # Strict context guardrail & prompt builder
├── requirements.txt              # Python dependencies
├── README.md                     # Setup and usage documentation
├── .env                          # Environment variable template (gitignored)
├── .gitignore
├── assets/
│   └── architecture_diagram.svg  # RAG pipeline workflow diagram
├── documents/
│   ├── Company_HR_Policy.pdf
│   ├── University_Academic_Handbook.pdf
│   └── IT_Security_Manual.pdf
├── vector_store/
│   └── saved_index/              # Persisted FAISS index & chunk metadata
└── tests/
    ├── run_evaluation.py         # Automated 17-question evaluation script
    └── test_questions.csv        # Verified retrieval & refusal results
```

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated 17-Question Evaluation
```bash
python tests/run_evaluation.py
```
