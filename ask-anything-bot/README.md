# PDF RAG Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions from PDF documents.

## Features

- PDF ingestion
- Text chunking
- Sentence Transformers embeddings
- ChromaDB vector storage
- Semantic search
- Groq LLM integration
- Source page citations
- Conversation memory

## Tech Stack

- Python
- ChromaDB
- Sentence Transformers
- Groq
- LangChain (PDF loading/chunking)

## Run

pip install -r requirements.txt

python pdf_ingest.py

python ask_pdf.py