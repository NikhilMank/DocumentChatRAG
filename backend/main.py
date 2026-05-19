import os
import hashlib
import json
import asyncio
from typing import List, AsyncGenerator
from contextlib import asynccontextmanager

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI as _OpenAI

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document as LCDocument


from ragas import evaluate as ragas_evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings as RagasHuggingFaceEmbeddings
from datasets import Dataset

CHROMA_DIR = "./chroma_db"
UPLOAD_DIR = "./uploads"
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
TOP_K = 5

os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

embed_kwargs = {"model": EMBED_MODEL}
if OPENAI_API_KEY:
    embed_kwargs["openai_api_key"] = OPENAI_API_KEY
if OPENAI_BASE_URL:
    embed_kwargs["openai_api_base"] = OPENAI_BASE_URL
embeddings = OpenAIEmbeddings(**embed_kwargs)
reranker = HuggingFaceCrossEncoder(model_name=RERANK_MODEL)

vectorstore = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

llm_kwargs = {"model": LLM_MODEL, "temperature": 0.3, "max_tokens": 1024}
if OPENAI_API_KEY:
    llm_kwargs["openai_api_key"] = OPENAI_API_KEY
if OPENAI_BASE_URL:
    llm_kwargs["openai_api_base"] = OPENAI_BASE_URL
llm = ChatOpenAI(**llm_kwargs)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""],
)

ragas_client_kwargs = {}
if OPENAI_API_KEY:
    ragas_client_kwargs["api_key"] = OPENAI_API_KEY
if OPENAI_BASE_URL:
    ragas_client_kwargs["base_url"] = OPENAI_BASE_URL
_ragas_client = _OpenAI(**ragas_client_kwargs)
ragas_llm = llm_factory(LLM_MODEL, client=_ragas_client)
ragas_embeddings = RagasHuggingFaceEmbeddings(model=EMBED_MODEL)

faithfulness.llm = ragas_llm
answer_relevancy.llm = ragas_llm
answer_relevancy.embeddings = ragas_embeddings
context_precision.llm = ragas_llm
context_recall.llm = ragas_llm
ragas_metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided documents. "
    "Always cite the source filename and page number when referencing information. "
    "If the documents don't contain relevant information, say so clearly."
)

TEST_QUESTIONS = [
    {"id": 1, "question": "What is the main topic of the first document?", "expected_answer": ""},
    {"id": 2, "question": "What are the key findings discussed in the documents?", "expected_answer": ""},
    {"id": 3, "question": "What methodology is used in the research?", "expected_answer": ""},
    {"id": 4, "question": "What conclusions are drawn from the results?", "expected_answer": ""},
    {"id": 5, "question": "What future work is suggested?", "expected_answer": ""},
]


class ChatRequest(BaseModel):
    message: str
    history: List[dict] = []
    top_k: int = TOP_K


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title="RAG Document Chat", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def retrieve(query: str, k: int = TOP_K) -> List[LCDocument]:
    return vectorstore.similarity_search(query, k=k * 2)


def rerank(query: str, docs: List[LCDocument], k: int = TOP_K) -> List[LCDocument]:
    if not docs:
        return []
    scores = reranker.score([(query, d.page_content) for d in docs])
    scored = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [d for d, _ in scored[:k]]


def format_sources(docs: List[LCDocument]) -> List[dict]:
    return [
        {
            "filename": d.metadata.get("filename", "unknown"),
            "page": d.metadata.get("page", 1),
            "text": d.page_content[:300],
        }
        for d in docs
    ]


def format_context(docs: List[LCDocument]) -> str:
    return "\n\n".join(
        f"[Source: {d.metadata.get('filename', 'unknown')}, "
        f"Page {d.metadata.get('page', 1)}]\n{d.page_content}"
        for d in docs
    )


def build_messages(question: str, context: str, history: List[dict]) -> List[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history:
        msgs.append({"role": h.get("role", "user"), "content": h.get("content", "")})
    msgs.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return msgs


async def stream_chat(messages: List[dict]) -> AsyncGenerator[str, None]:
    try:
        for chunk in llm.stream(messages):
            if chunk.content:
                yield chunk.content
    except Exception as e:
        yield f"\n\n[LLM Error: {str(e)}]"


def invoke_chat(question: str, docs: List[LCDocument]) -> str:
    if not docs:
        return ""
    context = format_context(docs)
    msgs = build_messages(question, context, [])
    return llm.invoke(msgs).content


# ---------------------------------------------------------------------------
# Document indexing
# ---------------------------------------------------------------------------

def index_document(filepath: str, filename: str) -> dict:
    loader = PyPDFLoader(filepath)
    pages = loader.load()
    if not pages:
        raise ValueError(f"No text could be extracted from {filename}")

    for p in pages:
        p.metadata["filename"] = filename

    chunks = text_splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i

    doc_ids = [hashlib.md5(f"{filename}_{i}".encode()).hexdigest() for i in range(len(chunks))]

    existing = vectorstore.get(where={"filename": filename})
    if existing and existing.get("ids"):
        vectorstore.delete(existing["ids"])

    vectorstore.add_documents(chunks, ids=doc_ids)
    return {"chunks": len(chunks), "filename": filename}


def update_expected_answers():
    store = vectorstore.get()
    if not store or not store.get("documents"):
        return

    filenames = sorted(set(m.get("filename", "") for m in (store.get("metadatas") or [])))
    sample = " ".join((store.get("documents") or [])[:20])[:2000]

    prompt = (
        "Based on the following document context, generate brief expected answers "
        "(1-2 sentences each) for these 5 questions. "
        "Return ONLY a JSON array with objects having `id` and `expected_answer` fields.\n\n"
        f"Documents: {', '.join(filenames)}\n"
        f"Sample content: {sample}\n\n"
        "Questions:\n"
        "1. What is the main topic of the first document?\n"
        "2. What are the key findings discussed in the documents?\n"
        "3. What methodology is used in the research?\n"
        "4. What conclusions are drawn from the results?\n"
        "5. What future work is suggested?"
    )

    try:
        resp = llm.invoke([{"role": "user", "content": prompt}])
        content = resp.content.strip()
        if content.startswith("```"):
            content = content.removeprefix("```").removesuffix("```").strip()
            if content.startswith("json"):
                content = content[4:].strip()
        answers = json.loads(content)
        for ans in answers:
            for tq in TEST_QUESTIONS:
                if tq["id"] == ans["id"]:
                    tq["expected_answer"] = ans.get("expected_answer", "")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# RAGAS evaluation helpers
# ---------------------------------------------------------------------------

def run_ragas_eval(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> dict:
    from ragas.run_config import RunConfig

    ds = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    result = ragas_evaluate(
        ds,
        metrics=ragas_metrics,
        raise_exceptions=False,
        batch_size=len(questions),
        run_config=RunConfig(max_retries=1, timeout=30),
    )

    df = result.to_pandas()
    scores = []
    for i in range(len(questions)):
        row = {}
        for key in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            try:
                val = float(df[key].iloc[i])
                row[key] = val if not (val != val) else 0.0
            except (KeyError, IndexError, TypeError):
                row[key] = 0.0
        scores.append(row)
    return scores


def build_results(questions_data: List[dict], answers: List[str], contexts: List[List[str]], scores: List[dict]) -> List[dict]:
    return [
        {
            "question_id": q["id"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "answer": answers[i],
            "retrieved_chunks": [c[:200] for c in contexts[i]],
            **scores[i],
        }
        for i, q in enumerate(questions_data)
    ]


# ---------------------------------------------------------------------------
# RAG pipeline (retrieve → rerank → format → answer)
# ---------------------------------------------------------------------------

def rag_pipeline(question: str, top_k: int = TOP_K) -> tuple[str, List[dict], List[LCDocument]]:
    docs = retrieve(question, k=top_k)
    docs = rerank(question, docs, k=top_k)
    context = format_context(docs) if docs else "No relevant documents found."
    sources = format_sources(docs) if docs else []
    return context, sources, docs


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

def _collection_count() -> int:
    store = vectorstore.get()
    return len(store.get("ids", [])) if store else 0


@app.get("/health")
def health():
    return {"status": "ok", "documents_indexed": _collection_count()}


@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    async def generate():
        loop = asyncio.get_event_loop()
        yield f"data: {json.dumps({'type': 'progress', 'current': 0, 'total': len(files)})}\n\n"
        results = []
        for i, file in enumerate(files):
            if not file.filename.lower().endswith(".pdf"):
                yield f"data: {json.dumps({'type': 'error', 'filename': file.filename, 'error': 'not a PDF'})}\n\n"
                continue

            filepath = os.path.join(UPLOAD_DIR, file.filename)
            content = await file.read()
            def _save(fp, c):
                with open(fp, "wb") as f:
                    f.write(c)
                return index_document(fp, file.filename)
            try:
                result = await loop.run_in_executor(None, _save, filepath, content)
                results.append(result)
                yield f"data: {json.dumps({'type': 'done', 'filename': file.filename, 'chunks': result['chunks'], 'current': i + 1, 'total': len(files)})}\n\n"
            except Exception as e:
                results.append({"filename": file.filename, "error": str(e)})
                yield f"data: {json.dumps({'type': 'error', 'filename': file.filename, 'error': str(e), 'current': i + 1, 'total': len(files)})}\n\n"

        if results:
            await loop.run_in_executor(None, update_expected_answers)

        yield f"data: {json.dumps({'type': 'complete', 'results': results, 'total_chunks': _collection_count()})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/documents")
def list_documents():
    store = vectorstore.get()
    filenames = sorted(set(m.get("filename", "") for m in (store.get("metadatas") or [])))
    return {"documents": filenames, "total_chunks": len(store.get("documents") or [])}


@app.post("/chat")
async def chat(req: ChatRequest):
    loop = asyncio.get_event_loop()
    context, sources, docs = await loop.run_in_executor(None, rag_pipeline, req.message, req.top_k)
    msgs = build_messages(req.message, context, req.history)

    async def generate():
        answer_chunks = []
        async for token in stream_chat(msgs):
            answer_chunks.append(token)
            yield f"data: {json.dumps({'token': token})}\n\n"

        full_answer = "".join(answer_chunks)
        yield f"data: {json.dumps({'done': True, 'sources': sources, 'answer': full_answer})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/test-questions")
def get_test_questions():
    return {"questions": TEST_QUESTIONS}


@app.post("/run-tests")
async def run_tests():
    questions: List[str] = []
    answers: List[str] = []
    contexts: List[List[str]] = []
    ground_truths: List[str] = []
    total = len(TEST_QUESTIONS)

    async def generate():
        loop = asyncio.get_event_loop()
        for i, tq in enumerate(TEST_QUESTIONS):
            yield f"data: {json.dumps({'type': 'progress', 'current': i, 'total': total, 'question': tq['question']})}\n\n"
            _, _, docs = await loop.run_in_executor(None, rag_pipeline, tq["question"], TOP_K)
            answer = await loop.run_in_executor(None, invoke_chat, tq["question"], docs)

            questions.append(tq["question"])
            answers.append(answer)
            contexts.append([d.page_content for d in docs])
            ground_truths.append(tq["expected_answer"])

        yield f"data: {json.dumps({'type': 'eval', 'current': total, 'total': total})}\n\n"
        try:
            ragas_scores = await loop.run_in_executor(None, run_ragas_eval, questions, answers, contexts, ground_truths)
            results = build_results(TEST_QUESTIONS, answers, contexts, ragas_scores)
        except Exception as e:
            err_scores = [{"faithfulness": 0, "answer_relevancy": 0, "context_precision": 0, "context_recall": 0} for _ in TEST_QUESTIONS]
            results = build_results(TEST_QUESTIONS, answers, contexts, err_scores)
            for r in results:
                r["error"] = str(e)

        averages = {}
        for key in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            vals = [r.get(key, 0) for r in results]
            averages[key] = round(sum(vals) / len(vals), 4)

        yield f"data: {json.dumps({'type': 'complete', 'results': results, 'average_scores': averages})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
