# Task: RAG Document Chat

A web app where users can upload a PDF and chat directly with it.

## Mandatory requirements:

- Upload field for PDFs (multiple simultaneously)

- Chunking, embedding and vector database (FAISS, ChromaDB or pgvector)

- Chat interface with answers including source information (page / text section); the chat knows which document the answer comes from.

- 5 hard-coded test questions with expected answers and automatically calculated retrieval score (e.g., via RAGAS or custom metric), score visible in the UI

- FastAPI backend, frontend Streamlit

- Runs via Docker Compose

- README with an explanation of the chosen chunking strategy and its impact on retrieval quality

- Streaming responses

- Re-ranking of retrieved chunks before the LLM call

- Deployment on a public URL