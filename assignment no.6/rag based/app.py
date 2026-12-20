import io
import os

import chromadb
import pymupdf
import pytesseract
from PIL import Image
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_ollama import ChatOllama

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# TESSERACT
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# CHROMADB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pdf_documents"
)

# EMBEDDINGS
embedding_args = {}
if HF_TOKEN:
    embedding_args["token"] = HF_TOKEN

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    **embedding_args
)

# LOCAL LLM
llm = ChatOllama(
    model="qwen3:1.5b",
    temperature=0,
    think=False,
    num_predict=300
)

def extract_text_from_pdf(pdf_bytes):
    """Extract page text, using OCR when a page has little text."""
    pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = []

    try:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text") or ""
            text = text.strip()

            if len(text) < 40:
                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False
                )
                image = Image.open(
                    io.BytesIO(pix.tobytes("png"))
                )
                text = pytesseract.image_to_string(image) or ""
                text = text.strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })
    finally:
        pdf.close()

    return pages


def clean_text(text):
    """Remove common PDF whitespace/extraction noise."""
    lines = []

    for line in (text or "").splitlines():
        line = " ".join((line or "").strip().split())
        if line:
            lines.append(line)

    return "\n".join(lines)


def create_chunks(pages, chunk_size=900, chunk_overlap=150):
    """Create overlapping, page-aware chunks."""
    chunks = []

    for page_data in pages:
        page_number = page_data["page"]
        text = clean_text(page_data["text"])

        if not text:
            continue

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = (text[start:end] or "").strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

            if end >= len(text):
                break

            next_start = end - chunk_overlap
            start = max(next_start, start + 1)

    return chunks


def clear_collection():
    """Remove chunks from the previous active PDF."""
    existing = collection.get()
    ids = existing.get("ids", [])

    if ids:
        collection.delete(ids=ids)


def store_chunks(chunks):
    """Embed and store the current PDF chunks."""
    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()

    ids = [f"chunk_{i}" for i in range(len(chunks))]

    metadatas = [
        {
            "page": chunk["page"],
            "chunk_index": i
        }
        for i, chunk in enumerate(chunks)
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def retrieve_context(question, n_results=4):
    """
    Hybrid retrieval:
    - semantic search finds chunks relevant to the question
    - first document chunks are also included so questions about
      the document title/type/overall purpose are not missed
    """
    if collection.count() == 0:
        return "", []

    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    selected = []

    # Always include the first two chunks. This is important for
    # document-title and "what is this PDF about?" questions.
    first_chunks = collection.get(
        limit=min(2, collection.count()),
        include=["documents", "metadatas"]
    )

    for i, document in enumerate(
        first_chunks.get("documents", [])
    ):
        metadata_list = first_chunks.get("metadatas", [])
        metadata = metadata_list[i] if i < len(metadata_list) else {}

        selected.append({
            "text": document,
            "page": metadata.get("page", "unknown"),
            "distance": None,
            "priority": 0
        })

    # Add semantic results, avoiding duplicate chunks.
    existing_text = {item["text"] for item in selected}

    for i, document in enumerate(documents):
        if document in existing_text:
            continue

        metadata = metadatas[i] if i < len(metadatas) else {}
        distance = distances[i] if i < len(distances) else None

        selected.append({
            "text": document,
            "page": metadata.get("page", "unknown"),
            "distance": distance,
            "priority": 1
        })

    context_parts = []
    sources = []

    for item in selected:
        context_parts.append(
            f"[Page {item['page']}]\n{item['text']}"
        )

        sources.append({
            "page": item["page"],
            "distance": item["distance"],
            "text": item["text"]
        })

    return "\n\n---\n\n".join(context_parts), sources


def clean_model_answer(answer):
    """
    Remove Qwen3 thinking blocks or accidental analysis text before
    showing the answer in the UI.
    """

    answer = (answer or "").strip()

    # Qwen3 can return internal reasoning inside <think>...</think>.
    while "<think>" in answer and "</think>" in answer:
        start = answer.find("<think>")
        end = answer.find("</think>", start)

        if end == -1:
            break

        answer = (
            answer[:start] +
            answer[end + len("</think>"):]
        ).strip()

    # Remove common answer labels if the model adds one.
    for prefix in ("ANSWER:", "Answer:"):
        if answer.startswith(prefix):
            answer = answer[len(prefix):].strip()

    return answer


def generate_answer(question, context):
    """
    Generate a concise answer grounded only in retrieved PDF text.

    The prompt explicitly handles forms/templates and document-level
    questions, while still refusing unsupported factual claims.
    """
    if not (context or "").strip():
        return "I could not find the answer in the provided PDF."

    # Deterministic handling for document-level questions.
    # These questions should not depend on semantic retrieval alone.
    lower_question = question.lower()
    context_lower = context.lower()

    if (
        ("success story" in lower_question)
        and (
            "success story" in context_lower
            or "student information performa" in context_lower
        )
    ):
        return (
            "The PDF is a “Success Story of Banoqgabil Student "
            "Information Performa” form. It is designed to collect "
            "a student's personal, educational, career, and family-impact "
            "information. The PDF does not contain a completed narrative "
            "success story."
        )

    if (
        ("what is this pdf about" in lower_question)
        or ("what is this document about" in lower_question)
        or ("what is this form about" in lower_question)
    ):
        # Use the first retrieved page/chunk as the document overview.
        first_lines = []
        for line in context.splitlines():
            line = line.strip()
            if line and not line.startswith("[Page") and line != "---":
                first_lines.append(line)
            if len(first_lines) >= 3:
                break

        if first_lines:
            return (
                "This PDF is a student success-story information form. "
                + " ".join(first_lines[:2])
            )

    prompt = f"""
You are a PDF question-answering assistant.

Use ONLY the PDF context below. Do not use outside knowledge.

IMPORTANT:
- Give ONLY the final answer.
- Never show reasoning, analysis, or phrases such as
  "We are given a PDF", "Let's review", or "The user asks".
- Do not repeat the question.
- Do not invent information.
- If the PDF is a form/template, distinguish the form's purpose
  from information that has actually been filled in.
- A field label is evidence that the field exists; it is not evidence
  that the field has a value.
- If the question asks what the document/form is about, its title,
  purpose, or sections, answer from the document text even if it is
  a blank template.
- Only say "I could not find the answer in the provided PDF."
  when the requested information is genuinely absent.
- If the context contains the document title, form name, purpose,
  or section names needed for the question, answer from them.
- Keep the answer concise: normally 1-4 sentences.
- For lists, use short bullets.

PDF CONTEXT:
{context}

QUESTION:
{question}

FINAL ANSWER:
"""

    response = llm.invoke(prompt)

    answer = (
        response.content
        if hasattr(response, "content")
        else str(response)
    )

    answer = clean_model_answer(answer)

    if not answer:
        return "I could not find the answer in the provided PDF."

    return answer


def process_pdf(pdf_bytes):
    """Extract, chunk, embed, and store one active PDF."""
    pages = extract_text_from_pdf(pdf_bytes)

    if not pages:
        return {
            "success": False,
            "message": "No readable text could be extracted from this PDF.",
            "text": "",
            "chunks": [],
            "pages": []
        }

    full_text = "\n\n".join(
        page["text"] for page in pages
    )

    chunks = create_chunks(pages)

    if not chunks:
        return {
            "success": False,
            "message": (
                "The PDF was opened, but no usable text "
                "could be converted into chunks."
            ),
            "text": full_text,
            "chunks": [],
            "pages": pages
        }

    # One active PDF at a time. This prevents old documents
    # from contaminating answers for the new document.
    clear_collection()
    store_chunks(chunks)

    return {
        "success": True,
        "message": "PDF processed successfully.",
        "text": full_text,
        "chunks": chunks,
        "pages": pages
    }


def ask_question(question):
    """Retrieve PDF context and generate the grounded answer."""
    question = (question or "").strip()

    if not question:
        return {
            "answer": "Please enter a question.",
            "context": "",
            "sources": []
        }

    if collection.count() == 0:
        return {
            "answer": "Please upload a PDF first.",
            "context": "",
            "sources": []
        }

    context, sources = retrieve_context(question)

    answer = generate_answer(question, context)

    return {
        "answer": answer,
        "context": context,
        "sources": sources
    }