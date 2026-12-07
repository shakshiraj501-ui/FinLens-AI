import asyncio
import sys
import os
import re
import json
import hashlib
from pathlib import Path
from urllib.parse import urljoin, urlparse
from typing import Optional, List
if sys.platform == "win32":
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

import httpx
import numpy as np


from bs4 import BeautifulSoup
from pypdf import PdfReader
from playwright.sync_api import sync_playwright

from google import genai
from google.genai import types
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

# ============================================================
# FINLENS AI - PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DOWNLOAD_DIR = BASE_DIR / "downloads"
UPLOAD_DIR = BASE_DIR / "uploads"
RAG_STORAGE_DIR = BASE_DIR / "rag_indexes"

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RAG_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# ENVIRONMENT
# ============================================================

ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
   "GEMINI_MODEL",
"gemini-3.5-flash-lite"
)
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip()
SEC_BASE_URL = "https://www.sec.gov"
SEC_DATA_URL = "https://data.sec.gov"


# ============================================================
# GEMINI CLIENT
# ============================================================

gemini_client = None

if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(
            api_key=GEMINI_API_KEY
        )
        print("Gemini client initialized")
    except Exception as e:
        print(
            "Gemini client initialization failed:",
            repr(e)
        )
else:
    print("WARNING: GEMINI_API_KEY not found")


# ============================================================
# EMBEDDING MODEL
# ============================================================

LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"

USE_LOCAL_EMBEDDINGS = SentenceTransformer is not None

EMBEDDING_MODEL = (
    LOCAL_EMBEDDING_MODEL
    if USE_LOCAL_EMBEDDINGS
    else GEMINI_EMBEDDING_MODEL
)

EMBEDDING_DIMENSIONS = (
    384 if USE_LOCAL_EMBEDDINGS else 768
)

EMBEDDING_BATCH_SIZE = 10

embedding_model = None


def get_embedding_model():
    global embedding_model

    if SentenceTransformer is None:
        raise RuntimeError("Local embedding model is unavailable")

    if embedding_model is None:
        print("Loading local embedding model...")
        embedding_model = SentenceTransformer(
            LOCAL_EMBEDDING_MODEL
        )
        print("Local embedding model loaded")

    return embedding_model


def generate_embeddings(texts, task_type):

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSIONS),
            dtype="float32"
        )

    if USE_LOCAL_EMBEDDINGS:
        model = get_embedding_model()

        embeddings = model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return np.asarray(embeddings, dtype="float32")

    if not gemini_client:
        raise RuntimeError("Gemini client is not initialized")

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]

        response = gemini_client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSIONS
            )
        )

        if not response.embeddings:
            raise RuntimeError("Gemini returned empty embeddings")

        if len(response.embeddings) != len(batch):
            raise RuntimeError("Embedding count does not match input count")

        for embedding in response.embeddings:
            all_embeddings.append(embedding.values)

    embeddings = np.asarray(all_embeddings, dtype="float32")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1

    return embeddings / norms


# ============================================================
# RAG STORAGE
# ============================================================

# In-memory RAG indexes.
#
# Structure:
# {
#     "filename.pdf": {
#         "index": FAISS index,
#         "chunks": [
#             {
#                 "text": "...",
#                 "page": 1,
#                 "filename": "..."
#             }
#         ]
#     }
# }

RAG_INDEXES = {}


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="FinLens AI API",
    description="Financial Intelligence powered by your documents",
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class ScrapeRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    question: str
    context: Optional[str] = ""
    filename: Optional[str] = None
    filenames: Optional[List[str]] = None
# ============================================================
# ROOT
# ============================================================

@app.get("/")
async def root():
    return {
        "message": "FinLens AI Backend is running",
        "docs": "http://127.0.0.1:8000/docs",
        "health": "http://127.0.0.1:8000/health"
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "gemini_configured": bool(GEMINI_API_KEY),
        "rag_indexes": len(RAG_INDEXES)
    }


# ============================================================
# SAFE FILENAME
# ============================================================

def safe_filename(filename: str) -> str:

    filename = filename.strip()

    filename = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        filename
    )

    filename = filename[:200]

    if not filename:
        filename = "document.pdf"

    return filename


# ============================================================
# DOCUMENT CATEGORY
# ============================================================

def categorize_document(url: str):

    text = url.lower()

    if "annual" in text:
        return "annual_report"

    if (
        "quarter" in text
        or "q1" in text
        or "q2" in text
        or "q3" in text
        or "q4" in text
        or "earnings" in text
    ):
        return "quarterly_report"

    if (
        "presentation" in text
        or "investor" in text
        or "slide" in text
        or "deck" in text
    ):
        return "presentation"

    if (
        "financial" in text
        or "statement" in text
        or "10-k" in text
        or "10-q" in text
    ):
        return "financial_document"

    return "other"


# ============================================================
# FIND PDF LINKS
# ============================================================

def find_pdf_links(html: str, base_url: str):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    links = set()

    # --------------------------------------------------------
    # A TAGS
    # --------------------------------------------------------

    for tag in soup.find_all("a"):

        href = tag.get("href")

        if not href:
            continue

        full_url = urljoin(
            base_url,
            href
        )

        if ".pdf" in full_url.lower():
            links.add(full_url)

    # --------------------------------------------------------
    # IFRAME / EMBED / OBJECT
    # --------------------------------------------------------

    for tag in soup.find_all(
        ["iframe", "embed", "object"]
    ):

        for attr in [
            "src",
            "data"
        ]:

            value = tag.get(attr)

            if not value:
                continue

            full_url = urljoin(
                base_url,
                value
            )

            if ".pdf" in full_url.lower():
                links.add(full_url)

    # --------------------------------------------------------
    # DATA ATTRIBUTES
    # --------------------------------------------------------

    for tag in soup.find_all(True):

        for attr in [
            "data-url",
            "data-href",
            "data-pdf"
        ]:

            value = tag.get(attr)

            if not value:
                continue

            full_url = urljoin(
                base_url,
                value
            )

            if ".pdf" in full_url.lower():
                links.add(full_url)

    # --------------------------------------------------------
    # REGEX FALLBACK
    # --------------------------------------------------------

    pattern = (
        r'https?://[^\s"\']+\.pdf'
        r'(?:\?[^\s"\']*)?'
    )

    matches = re.findall(
        pattern,
        html,
        re.IGNORECASE
    )

    for match in matches:

        clean_url = match.rstrip(
            ".,);]}"
        )

        links.add(clean_url)

    return sorted(links)


# ============================================================
# PLAYWRIGHT SYNC SCRAPER
# ============================================================

def scrape_with_playwright_sync(url: str):

    browser = None

    try:

        print()
        print("=" * 70)
        print("FINLENS AI - STARTING PLAYWRIGHT SCRAPE")
        print("=" * 70)
        print("URL:", url)

        with sync_playwright() as p:

            print("Launching Chromium...")

            browser = p.chromium.launch(
                headless=True
            )

            print(
                "Chromium launched successfully"
            )

            page = browser.new_page(
                user_agent=(
                    "Mozilla/5.0 "
                    "(Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 "
                    "(KHTML, like Gecko) "
                    "Chrome/131.0.0.0 "
                    "Safari/537.36"
                )
            )

            print("Opening website...")

            response = page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=60000
            )

            print(
                "Page opened successfully"
            )

            status = None

            if response:
                status = response.status

            print(
                "HTTP Status:",
                status
            )

            print(
                "Waiting for page content..."
            )

            page.wait_for_timeout(5000)

            final_url = page.url

            print(
                "Final URL:",
                final_url
            )

            title = page.title()

            print(
                "Title:",
                title
            )

            html = page.content()

            print(
                "HTML length:",
                len(html)
            )

            print(
                "Searching PDF links..."
            )

            pdf_links = find_pdf_links(
                html,
                final_url
            )

            links = page.locator("a").all()

            print(
                "Checking DOM links:",
                len(links)
            )

            for link in links:

                try:

                    href = link.get_attribute(
                        "href"
                    )

                    if not href:
                        continue

                    full_url = urljoin(
                        final_url,
                        href
                    )

                    if ".pdf" in full_url.lower():

                        pdf_links.append(
                            full_url
                        )

                except Exception:
                    continue

            pdf_links = sorted(
                set(pdf_links)
            )

            print(
                "PDF links found:",
                len(pdf_links)
            )

            documents = []

            for pdf_url in pdf_links:

                parsed = urlparse(
                    pdf_url
                )

                filename = Path(
                    parsed.path
                ).name

                if not filename:
                    filename = "document.pdf"

                filename = safe_filename(
                    filename
                )

                if not filename.lower().endswith(
                    ".pdf"
                ):
                    filename += ".pdf"

                documents.append(
                    {
                        "filename": filename,
                        "url": pdf_url,
                        "category": categorize_document(
                            pdf_url
                        )
                    }
                )

            browser.close()

            browser = None

            print("Browser closed")

            print("=" * 70)
            print("SCRAPING COMPLETED")
            print(
                "PDF COUNT:",
                len(documents)
            )
            print("=" * 70)

            return {
                "success": True,
                "url": url,
                "final_url": final_url,
                "title": title,
                "status": status,
                "pdf_count": len(documents),
                "documents": documents
            }

    except Exception as e:

        error_message = (
            f"{type(e).__name__}: "
            f"{repr(e)}"
        )

        print()
        print("=" * 70)
        print("PLAYWRIGHT SCRAPING ERROR")
        print("=" * 70)
        print(
            "ERROR TYPE:",
            type(e).__name__
        )
        print(
            "ERROR:",
            repr(e)
        )
        print("=" * 70)

        if browser:

            try:
                browser.close()
            except Exception:
                pass

        return {
            "success": False,
            "url": url,
            "pdf_count": 0,
            "documents": [],
            "error": error_message
        }


# ============================================================
# ASYNC PLAYWRIGHT WRAPPER
# ============================================================

async def scrape_with_playwright(url: str):

    return await asyncio.to_thread(
        scrape_with_playwright_sync,
        url
    )


# ============================================================
# DOWNLOAD PDF
# ============================================================

async def download_pdf(
    pdf_url: str,
    filename: str
):

    filename = safe_filename(
        filename
    )

    if not filename.lower().endswith(
        ".pdf"
    ):
        filename += ".pdf"

    output_path = (
        DOWNLOAD_DIR / filename
    )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 "
            "(Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 "
            "(KHTML, like Gecko) "
            "Chrome/131.0.0.0 "
            "Safari/537.36"
        ),
        "Accept": (
            "application/pdf,"
            "application/octet-stream,"
            "*/*"
        ),
        "Referer": (
            "https://investor.apple.com/"
        )
    }

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=60,
        headers=headers
    ) as client:

        response = await client.get(
            pdf_url
        )

        response.raise_for_status()

        content = response.content

    output_path.write_bytes(
        content
    )

    return {
        "filename": filename,
        "path": str(output_path),
        "size": len(content),
        "url": pdf_url
    }


# ============================================================
# PDF TEXT EXTRACTION
# PAGE-WISE
# ============================================================

def extract_pdf_text(
    pdf_path: Path
):

    try:

        reader = PdfReader(
            str(pdf_path)
        )

        pages = len(
            reader.pages
        )

        text_parts = []
        page_data = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            try:

                text = page.extract_text() or ""

                text = text.strip()

                if text:

                    text_parts.append(
                        text
                    )

                    page_data.append(
                        {
                            "page": page_number,
                            "text": text
                        }
                    )

            except Exception:

                continue

        full_text = "\n\n".join(
            text_parts
        )

        return {
            "pages": pages,
            "text": full_text,
            "text_length": len(full_text),
            "page_data": page_data
        }

    except Exception as e:

        return {
            "pages": 0,
            "text": "",
            "text_length": 0,
            "page_data": [],
            "error": (
                f"{type(e).__name__}: "
                f"{repr(e)}"
            )
        }


# ============================================================
# TEXT CHUNKING
# ============================================================

def create_chunks(
    page_data,
    filename,
    chunk_size=1000,
    overlap=150
):

    chunks = []

    for page_item in page_data:

        page_number = page_item["page"]
        text = page_item["text"]

        if not text:
            continue

        start = 0
        text_length = len(text)

        while start < text_length:

            end = min(
                start + chunk_size,
                text_length
            )

            chunk_text = text[
                start:end
            ].strip()

            if chunk_text:

                chunks.append(
                    {
                        "text": chunk_text,
                        "page": page_number,
                        "filename": filename
                    }
                )

            if end >= text_length:
                break

            start = end - overlap

            if start < 0:
                start = 0

    return chunks



# ============================================================
# PERSISTENT RAG STORAGE
# ============================================================

def get_rag_storage_paths(filename: str):
    key = hashlib.sha256(
        filename.encode("utf-8")
    ).hexdigest()

    return (
        RAG_STORAGE_DIR / f"{key}.npy",
        RAG_STORAGE_DIR / f"{key}.json"
    )

def rag_index_is_saved(filename: str) -> bool:
    embeddings_path, chunks_path = get_rag_storage_paths(filename)

    if not embeddings_path.exists() or not chunks_path.exists():
        return False

    try:
        embeddings = np.load(
            embeddings_path,
            mmap_mode="r",
            allow_pickle=False
        )

        if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIMENSIONS:
            return False

        chunks = json.loads(
            chunks_path.read_text(encoding="utf-8")
        )

        return len(embeddings) == len(chunks)

    except Exception:
        return False

def save_rag_index(filename: str, embeddings, chunks):
    embeddings_path, chunks_path = get_rag_storage_paths(filename)

    with embeddings_path.open("wb") as file:
        np.save(
            file,
            np.asarray(embeddings, dtype="float32")
        )

    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False),
        encoding="utf-8"
    )

    print("RAG index saved to disk:", filename)


def load_rag_index(filename: str):
    embeddings_path, chunks_path = get_rag_storage_paths(filename)

    if not rag_index_is_saved(filename):
        return None

    with embeddings_path.open("rb") as file:
        embeddings = np.load(file, allow_pickle=False)

    chunks = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )

    if len(embeddings) != len(chunks):
        raise ValueError("Saved RAG embeddings and chunks do not match")

    return {
        "embeddings": embeddings,
        "chunks": chunks
    }


# ============================================================
# BUILD RAG INDEX
# ============================================================

def build_rag_index(
    filename: str,
    pdf_path: Path
):

    print()
    print("=" * 70)
    print("BUILDING RAG INDEX")
    print("Document:", filename)
    print("=" * 70)

    extracted = extract_pdf_text(
        pdf_path
    )

    page_data = extracted.get(
        "page_data",
        []
    )

    if not page_data:

        raise ValueError(
            "No readable text found in PDF"
        )

    chunks = create_chunks(
        page_data,
        filename
    )

    if not chunks:

        raise ValueError(
            "Could not create text chunks"
        )

    print(
        "Pages:",
        extracted.get("pages", 0)
    )

    print(
        "Chunks:",
        len(chunks)
    )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(
        texts,
        "RETRIEVAL_DOCUMENT"
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    save_rag_index(
        filename,
        embeddings,
        chunks
    )

    RAG_INDEXES[filename] = {
        "embeddings": embeddings,
        "chunks": chunks
    }

    print(
        "NumPy vectors:",
        len(embeddings)
    )

    print("=" * 70)
    print("RAG INDEX READY")
    print("=" * 70)

    return {
        "filename": filename,
        "pages": extracted.get(
            "pages",
            0
        ),
        "chunks": len(chunks),
        "vectors": len(embeddings)
    }


# ============================================================
# FIND PDF PATH
# ============================================================

def find_pdf_path(
    filename: str
):

    safe_name = safe_filename(
        filename
    )

    upload_path = (
        UPLOAD_DIR / safe_name
    )

    download_path = (
        DOWNLOAD_DIR / safe_name
    )

    if upload_path.exists():
        return upload_path

    if download_path.exists():
        return download_path

    return None


# ============================================================
# GET OR BUILD RAG INDEX
# ============================================================

def get_or_build_rag_index(
    filename: str
):

    if filename in RAG_INDEXES:

        return RAG_INDEXES[
            filename
        ]

    saved_index = load_rag_index(filename)

    if saved_index is not None:
        RAG_INDEXES[filename] = saved_index
        print("RAG index loaded from disk:", filename)
        return saved_index

    pdf_path = find_pdf_path(
        filename
    )

    if not pdf_path:

        raise FileNotFoundError(
            f"PDF not found: {filename}"
        )

    build_rag_index(
        filename,
        pdf_path
    )

    return RAG_INDEXES[
        filename
    ]


# ============================================================
# SEARCH RAG
# ============================================================



def search_rag(filename: str, question: str, top_k=5):

    rag_data = get_or_build_rag_index(filename)
    embeddings = rag_data["embeddings"]
    chunks = rag_data["chunks"]

    if not chunks:
        return []

    question_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )

    semantic_scores = np.dot(
        embeddings,
        question_embedding[0]
    )

    question_lower = question.lower()

    product_question = any(
        phrase in question_lower
        for phrase in [
            "main products",
            "products and services",
            "product and service",
            "what products",
            "which products",
            "product portfolio",
            "main services",
            "product lines"
        ]
    )

    financial_question = any(
        term in question_lower
        for term in [
            "net income",
            "net sales",
            "revenue",
            "consolidated statements of operations",
            "operating income",
            "gross margin"
        ]
    )

    financial_terms = []

    if "net income" in question_lower:
        financial_terms.append("net income")

    if any(term in question_lower for term in ["net sales", "revenue"]):
        financial_terms.extend(["total net sales", "net sales"])

    if "operating income" in question_lower:
        financial_terms.append("operating income")

    if "gross margin" in question_lower:
        financial_terms.append("gross margin")

    keywords = [
        word.lower()
        for word in re.findall(r"[A-Za-z0-9]+", question)
        if len(word) > 2
    ]

    ranked = []

    for index, chunk in enumerate(chunks):

        text_lower = chunk["text"].lower()

        matches = sum(
            1 for word in keywords
            if word in text_lower
        )

        keyword_score = (
            matches / len(keywords)
            if keywords else 0
        )

        score = (
            0.75 * float(semantic_scores[index])
            + 0.25 * keyword_score
        )

        ranked.append({
            "text": chunk["text"],
            "page": chunk["page"],
            "filename": chunk["filename"],
            "score": score,
            "_index": index
        })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []
    selected_indices = set()
    used_texts = set()

    def add_chunk(item):

        normalized = re.sub(
            r"\s+",
            " ",
            item["text"].lower()
        ).strip()

        if item["_index"] in selected_indices:
            return

        if normalized in used_texts:
            return

        selected.append(item)
        selected_indices.add(item["_index"])
        used_texts.add(normalized)

    # Category-wise retrieval for broad product questions
    if product_question:

        categories = {
            "iPhone": ["iphone"],
            "Mac": ["macbook", "imac", "mac mini", "mac studio"],
            "iPad": ["ipad"],
            "Wearables": ["wearables", "apple watch", "airpods", "vision pro"],
            "Services": ["services", "applecare", "advertising"]
        }

        for category, terms in categories.items():

            category_matches = []

            for item in ranked:

                if item["page"] != "Item 1.":
                    continue

                text_lower = item["text"].lower()

                if any(term in text_lower for term in terms):
                    category_matches.append(item)

            if category_matches:
                add_chunk(category_matches[0])

    # Prioritize exact financial statement chunks for financial questions
    if financial_question and financial_terms:

        financial_matches = []
        requested_years = re.findall(r"\\b(?:20\\d{2})\\b", question_lower)

        for item in ranked:

            text_lower = item["text"].lower()

            if not any(term in text_lower for term in financial_terms):
                continue

            year_matches = sum(
                1 for year in requested_years
                if year in text_lower
            )

            is_operations_statement = (
                "consolidated statements of operations" in text_lower
            )

            is_item_8 = "item 8" in str(item["page"]).lower()

            financial_matches.append((
                is_operations_statement,
                year_matches,
                is_item_8,
                item["score"],
                item
            ))

        financial_matches.sort(
            key=lambda match: match[:4],
            reverse=True
        )

        for match in financial_matches:
            if len(selected) >= top_k:
                break
            add_chunk(match[4])

    # Fill remaining slots using semantic ranking
    for item in ranked:

        if len(selected) >= top_k:
            break

        add_chunk(item)

    # Remove internal ranking field
    for item in selected:
        item.pop("_index", None)

    return selected[:top_k]


# ============================================================
# GEMINI ANSWER
# ============================================================

def generate_gemini_answer(
    question: str,
    retrieved_chunks,
    filename: str
):

    if not GEMINI_API_KEY:

        raise RuntimeError(
            "GEMINI_API_KEY is not configured in .env"
        )

    if gemini_client is None:

        raise RuntimeError(
            "Gemini client is not initialized"
        )

    context_parts = []

    for item in retrieved_chunks:

        context_parts.append(
            (
                f"[Page {item['page']}]\n"
                f"{item['text']}"
            )
        )

    context_text = "\n\n".join(
        context_parts
    )

    prompt = f"""
You are FinLens AI, a financial document analysis assistant.

You must answer the user's question using ONLY the provided document context.

Document:
{filename}

User question:
{question}

Retrieved document context:
{context_text}

Instructions:
1. Answer clearly and directly using only the retrieved document context.
2. Never invent financial values, dates, units, or page numbers.
3. If information is missing from the context, clearly say so.
4. Use financial terminology correctly and distinguish quarterly values from year-to-date values.
5. Mention the exact source page numbers for each financial value.
6. Preserve the exact numerical values and their units from the document.
7. For percentage change, ALWAYS use this formula:
   ((Current Period Value - Previous Period Value) / Previous Period Value) * 100.
8. Always use the previous period value as the denominator.
9. Calculate the percentage independently from the exact financial values. Do not copy rounded percentage changes from other tables.
10. Show the substituted values, numerator, denominator, and final percentage.
11. Verify the arithmetic before presenting the final answer.
12. A negative percentage means a decrease; a positive percentage means an increase.
13. For multiple financial metrics, present each metric separately with both period values, percentage change, formula, and source pages.
14. If the context does not contain enough information to calculate a percentage, say so instead of guessing.
15. Keep the answer clear, structured, and concise.

Answer:
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    answer = getattr(
        response,
        "text",
        None
    )

    if not answer:

        return (
            "Gemini returned an empty response."
        )

    return answer.strip()
# ============================================================
# GEMINI MULTI-DOCUMENT COMPARISON
# ============================================================

def generate_gemini_comparison_answer(
    question: str,
    retrieved_chunks,
    filenames: List[str]
):
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in .env"
        )

    if gemini_client is None:
        raise RuntimeError(
            "Gemini client is not initialized"
        )

    context_parts = []

    for item in retrieved_chunks:
        context_parts.append(
            f"[Document: {item['filename']}]\n"
            f"[Page: {item['page']}]\n"
            f"{item['text']}"
        )

    context_text = "\n\n".join(context_parts)

    document_names = "\n".join(
        f"- {name}" for name in filenames
    )

    prompt = f"""
You are FinLens AI, a professional financial document comparison assistant.

Selected documents:
{document_names}

User question:
{question}

Retrieved document context:
{context_text}

Instructions:
1. Use ONLY the provided document context.
2. Keep every company's and report's information separate.
3. Never mix financial values from different companies.
4. Identify each report by its exact filename.
5. Mention exact page numbers for financial values.
6. Preserve exact values and units from the reports.
7. Compare equivalent financial metrics and periods.
8. For percentage change, use:
   ((Current Value - Previous Value) / Previous Value) * 100.
9. Show the substituted values and final calculation.
10. Verify arithmetic before presenting the answer.
11. Clearly identify increases and decreases.
12. If a value is missing, say so instead of guessing.
13. Do not assume two reports cover equivalent periods.
14. Use a comparison table when appropriate.
15. Cite filename and page number for important values.

Answer:
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    answer = getattr(response, "text", None)

    if not answer:
        return "Gemini returned an empty response."

    return answer.strip()


# ============================================================
# API - SCRAPE
# ============================================================

@app.post("/api/scrape")
async def scrape(
    request: ScrapeRequest
):

    print(
        "SCRAPE REQUEST:",
        request.url
    )

    result = await scrape_with_playwright(
        request.url
    )

    return result


# ============================================================
# API - DOWNLOAD SINGLE PDF
# ============================================================

@app.post("/api/download-pdf")
async def download_single_pdf(
    url: str,
    filename: str
):
    try:
        result = await download_pdf(
            url,
            filename
        )

        pdf_path = Path(result["path"])

        rag_result = await asyncio.to_thread(
            build_rag_index,
            result["filename"],
            pdf_path
        )

        extracted = extract_pdf_text(pdf_path)

        return {
            "success": True,
            "filename": result["filename"],
            "size": result["size"],
            "pages": extracted.get("pages", 0),
            "text_length": extracted.get("text_length", 0),
            "preview": extracted.get("text", "")[:3000],
            "rag_ready": True,
            "chunks": rag_result["chunks"],
            "vectors": rag_result["vectors"]
        }

    except Exception as e:
        print("DOWNLOAD / RAG ERROR:", repr(e))

        return {
            "success": False,
            "error": f"{type(e).__name__}: {repr(e)}",
            "rag_ready": False
        }
# ============================================================
# API - DOWNLOAD ALL
# ============================================================

@app.post("/api/download-all")
async def download_all(
    request: ScrapeRequest
):

    print()
    print("=" * 70)
    print("DOWNLOAD ALL REQUEST")
    print("=" * 70)
    print(
        "Website:",
        request.url
    )

    scrape_result = await scrape_with_playwright(
        request.url
    )

    if not scrape_result.get(
        "success"
    ):

        error_message = scrape_result.get(
            "error",
            "Unknown scraping error"
        )

        return {
            "success": False,
            "message": "Scraping failed",
            "error": error_message
        }

    documents = scrape_result.get(
        "documents",
        []
    )

    print(
        "Total documents:",
        len(documents)
    )

    downloaded = []
    failed = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        pdf_url = document["url"]
        filename = document["filename"]

        print()
        print(
            f"[{index}/{len(documents)}]"
        )

        print(
            "Downloading:",
            filename
        )

        try:

            result = await download_pdf(
                pdf_url,
                filename
            )

            downloaded.append(
                {
                    "filename": result[
                        "filename"
                    ],
                    "url": pdf_url,
                    "size": result[
                        "size"
                    ],
                    "category": document[
                        "category"
                    ]
                }
            )

            print("SUCCESS")

        except Exception as e:

            error_message = (
                f"{type(e).__name__}: "
                f"{repr(e)}"
            )

            print(
                "FAILED:",
                error_message
            )

            failed.append(
                {
                    "filename": filename,
                    "url": pdf_url,
                    "error": error_message
                }
            )

    print()
    print("=" * 70)
    print("DOWNLOAD ALL COMPLETED")
    print("=" * 70)

    return {
        "success": True,
        "website": request.url,
        "total_found": len(documents),
        "downloaded_count": len(downloaded),
        "failed_count": len(failed),
        "downloaded": downloaded,
        "failed": failed
    }


# ============================================================
# API - DOCUMENTS
# ============================================================


# ============================================================
# API - BULK RAG PROCESSING
# ============================================================

@app.post("/api/process-all")
async def process_all(limit: int = 5):

    limit = max(1, min(limit, 5))

    pdf_files = sorted(
        DOWNLOAD_DIR.glob("*.pdf")
    )

    pending = [
        pdf for pdf in pdf_files
        if (
            pdf.name not in RAG_INDEXES
            and not rag_index_is_saved(pdf.name)
        )
    ]

    batch = pending[:limit]

    processed = []
    failed = []

    for index, pdf_path in enumerate(batch, start=1):

        print()
        print(f"[RAG {index}/{len(batch)}]")
        print("Processing:", pdf_path.name)

        try:
            result = await asyncio.to_thread(
                build_rag_index,
                pdf_path.name,
                pdf_path
            )

            processed.append(result)

        except Exception as e:
            error_message = f"{type(e).__name__}: {repr(e)}"

            print("RAG FAILED:", error_message)

            failed.append({
                "filename": pdf_path.name,
                "error": error_message
            })

    remaining = sum(
        1 for pdf in DOWNLOAD_DIR.glob("*.pdf")
        if (
            pdf.name not in RAG_INDEXES
            and not rag_index_is_saved(pdf.name)
        )
    )

    return {
        "success": True,
        "total_files": len(pdf_files),
        "processed_count": len(processed),
        "failed_count": len(failed),
        "remaining_count": remaining,
        "processed": processed,
        "failed": failed
    }

@app.get("/api/documents")
async def get_documents():

    documents = []

    # --------------------------------------------------------
    # DOWNLOADS
    # --------------------------------------------------------

    for pdf_path in DOWNLOAD_DIR.glob(
        "*.pdf"
    ):

        try:

            stat = pdf_path.stat()

            documents.append(
                {
                    "filename": pdf_path.name,
                    "path": str(pdf_path),
                    "size": stat.st_size,
                    "category": categorize_document(
                        pdf_path.name
                    ),
                    "rag_ready": (
                        pdf_path.name in RAG_INDEXES
                        or rag_index_is_saved(pdf_path.name)
                    )
                }
            )

        except Exception:
            continue

    # --------------------------------------------------------
    # UPLOADS
    # --------------------------------------------------------

    for pdf_path in UPLOAD_DIR.glob(
        "*.pdf"
    ):

        try:

            stat = pdf_path.stat()

            documents.append(
                {
                    "filename": pdf_path.name,
                    "path": str(pdf_path),
                    "size": stat.st_size,
                    "category": categorize_document(
                        pdf_path.name
                    ),
                    "rag_ready": (
                        pdf_path.name in RAG_INDEXES
                        or rag_index_is_saved(pdf_path.name)
                    )
                }
            )

        except Exception:
            continue

    return {
        "success": True,
        "count": len(documents),
        "documents": documents
    }


# ============================================================
# API - UPLOAD
# ============================================================

@app.post("/api/upload")
async def upload_pdf(
    file: UploadFile = File(...)
):
    try:
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename missing"
            )

        filename = safe_filename(file.filename)

        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed"
            )

        stem = Path(filename).stem
        extension = Path(filename).suffix
        counter = 1

        while (
            (UPLOAD_DIR / filename).exists()
            or (DOWNLOAD_DIR / filename).exists()
        ):
            filename = f"{stem}__uploaded_{counter}{extension}"
            counter += 1

        output_path = UPLOAD_DIR / filename
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty"
            )

        output_path.write_bytes(content)

        extracted = extract_pdf_text(output_path)

        rag_result = build_rag_index(
            filename,
            output_path
        )

        return {
            "success": True,
            "filename": filename,
            "size": len(content),
            "pages": rag_result["pages"],
            "chunks": rag_result["chunks"],
            "vectors": rag_result["vectors"],
            "rag_ready": True,
            "text_length": extracted.get("text_length", 0),
            "preview": extracted.get("text", "")[:3000]
        }

    except HTTPException:
        raise

    except Exception as e:
        return {
            "success": False,
            "error": f"{type(e).__name__}: {repr(e)}"
        }

@app.post("/api/analyze")
async def analyze_pdf(
    file: UploadFile = File(...)
):

    try:

        if not file.filename:

            raise HTTPException(
                status_code=400,
                detail="Filename missing"
            )

        filename = safe_filename(
            file.filename
        )

        if not filename.lower().endswith(
            ".pdf"
        ):

            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed"
            )

        output_path = (
            UPLOAD_DIR / filename
        )

        content = await file.read()

        output_path.write_bytes(
            content
        )

        extracted = extract_pdf_text(
            output_path
        )

        if not extracted.get(
            "text"
        ):

            return {
                "success": False,
                "filename": filename,
                "message": (
                    "PDF was uploaded but "
                    "no readable text was found."
                )
            }

        # ----------------------------------------------------
        # BUILD RAG INDEX
        # ----------------------------------------------------

        rag_result = await asyncio.to_thread(
            build_rag_index,
            filename,
            output_path
        )

        return {
            "success": True,
            "filename": filename,
            "pages": extracted.get(
                "pages",
                0
            ),
            "text_length": extracted.get(
                "text_length",
                0
            ),
            "chunks": rag_result[
                "chunks"
            ],
            "vectors": rag_result[
                "vectors"
            ],
            "preview": extracted.get(
                "text",
                ""
            )[:5000],
            "message": (
                "PDF processed successfully. "
                "RAG index created and ready "
                "for Gemini questions."
            )
        }

    except HTTPException:
        raise

    except Exception as e:

        print(
            "ANALYZE ERROR:",
            repr(e)
        )

        return {
            "success": False,
            "error": (
                f"{type(e).__name__}: "
                f"{repr(e)}"
            )
        }


# ============================================================
# API - CHAT / RAG + GEMINI
# ============================================================

@app.post("/api/chat")
async def chat(
    request: ChatRequest
):

    try:

        question = request.question.strip()

        if not question:

            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        # ----------------------------------------------------
        # If filename is provided, use document RAG
        # ----------------------------------------------------

                # ----------------------------------------------------
        # MULTI-DOCUMENT COMPARISON RAG
        # ----------------------------------------------------

        if request.filenames:

            if len(request.filenames) < 2 or len(request.filenames) > 5:
                raise HTTPException(
                    status_code=400,
                    detail="Select between 2 and 5 documents for comparison."
                )

            filenames = list(dict.fromkeys(
                safe_filename(name)
                for name in request.filenames
            ))

            if len(filenames) < 2:
                raise HTTPException(
                    status_code=400,
                    detail="Please select at least 2 different documents."
                )

            for filename in filenames:

                if not filename.lower().endswith(".pdf"):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid PDF filename: {filename}"
                    )

                if not find_pdf_path(filename):
                    raise HTTPException(
                        status_code=404,
                        detail=f"Document not found: {filename}"
                    )

            retrieved_chunks = []

            for filename in filenames:

                chunks = await asyncio.to_thread(
                    search_rag,
                    filename,
                    question,
                    5
                )

                retrieved_chunks.extend(chunks)

            if not retrieved_chunks:
                return {
                    "success": False,
                    "message": "No relevant information found in selected documents.",
                    "sources": []
                }

            answer = await asyncio.to_thread(
                generate_gemini_comparison_answer,
                question,
                retrieved_chunks,
                filenames
            )

            sources = []

            for item in retrieved_chunks:
                sources.append({
                    "filename": item["filename"],
                    "page": item["page"],
                    "score": round(item["score"], 4),
                    "preview": item["text"][:250]
                })

            return {
                "success": True,
                "question": question,
                "filenames": filenames,
                "answer": answer,
                "sources": sources,
                "context_used": True,
                "rag": True,
                "model": GEMINI_MODEL
            }


        if request.filename:

            filename = safe_filename(
                request.filename
            )

            retrieved_chunks = await asyncio.to_thread(
                search_rag,
                filename,
                question,
                8
            )

            if not retrieved_chunks:

                return {
                    "success": True,
                    "question": question,
                    "filename": filename,
                    "answer": (
                        "I could not find relevant "
                        "information in this document."
                    ),
                    "sources": [],
                    "context_used": False
                }

            # ------------------------------------------------
            # GEMINI
            # ------------------------------------------------

            answer = await asyncio.to_thread(
                generate_gemini_answer,
                question,
                retrieved_chunks,
                filename
            )

            # ------------------------------------------------
            # SOURCES
            # ------------------------------------------------

            sources = []

            for item in retrieved_chunks:

                sources.append(
                    {
                        "filename": item[
                            "filename"
                        ],
                        "page": item[
                            "page"
                        ],
                        "score": round(
                            item["score"],
                            4
                        ),
                        "preview": item[
                            "text"
                        ][:250]
                    }
                )

            return {
                "success": True,
                "question": question,
                "filename": filename,
                "answer": answer,
                "sources": sources,
                "context_used": True,
                "rag": True,
                "model": GEMINI_MODEL
            }

        # ----------------------------------------------------
        # Manual context mode
        # ----------------------------------------------------

        if request.context:

            if not GEMINI_API_KEY:

                raise RuntimeError(
                    "GEMINI_API_KEY is not configured"
                )

            prompt = f"""
You are FinLens AI.

Answer the user's question using only the provided context.

Context:
{request.context}

Question:
{question}

Do not invent information.
If the context does not contain the answer, say so clearly.

Answer:
"""

            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            answer = getattr(
                response,
                "text",
                None
            )

            return {
                "success": True,
                "question": question,
                "answer": (
                    answer.strip()
                    if answer
                    else "No answer generated."
                ),
                "context_used": True,
                "rag": False
            }

        # ----------------------------------------------------
        # No filename and no context
        # ----------------------------------------------------

        return {
            "success": False,
            "question": question,
            "answer": (
                "Please provide a filename so FinLens AI "
                "can search that PDF."
            ),
            "context_used": False,
            "rag": False
        }

    except HTTPException:
        raise

    except Exception as e:

        print(
            "CHAT ERROR:",
            repr(e)
        )

        return {
            "success": False,
            "question": request.question,
            "error": (
                f"{type(e).__name__}: "
                f"{repr(e)}"
            )
        }


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
async def startup_event():

    print()
    print("=" * 70)
    print("FINLENS AI BACKEND STARTED")
    print("=" * 70)

    print(
        "Swagger:",
        "http://127.0.0.1:8000/docs"
    )

    print(
        "Health:",
        "http://127.0.0.1:8000/health"
    )

    print(
        "Downloads:",
        DOWNLOAD_DIR
    )

    print(
        "Uploads:",
        UPLOAD_DIR
    )

    print(
        "Gemini configured:",
        bool(GEMINI_API_KEY)
    )

    print(
        "Gemini model:",
        GEMINI_MODEL
    )

    print(
        "RAG embedding model:",
        EMBEDDING_MODEL
    )

    print(
        "RAG embedding dimensions:",
        EMBEDDING_DIMENSIONS
    )

    print("=" * 70)
# ============================================================
# SEC HELPER FUNCTIONS
# ============================================================

SEC_HEADERS = {
    "User-Agent": SEC_USER_AGENT or "FinLensAI contact@example.com",
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov"
}


async def get_sec_company_tickers():
    if not SEC_USER_AGENT:
        raise HTTPException(
            status_code=500,
            detail="SEC_USER_AGENT missing in .env"
        )

    url = f"{SEC_BASE_URL}/files/company_tickers.json"

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            url,
            headers=SEC_HEADERS
        )
        response.raise_for_status()
        return response.json()


async def search_sec_company(company_name: str):
    companies = await get_sec_company_tickers()

    matches = []

    for item in companies.values():
        name = item.get("title", "")

        if company_name.lower() in name.lower():
            matches.append({
                "name": name,
                "cik": str(item.get("cik_str", "")).zfill(10),
                "ticker": item.get("ticker", "")
            })

    return matches[:10]


async def get_sec_submissions(cik: str):
    cik = str(cik).zfill(10)

    url = f"{SEC_DATA_URL}/submissions/CIK{cik}.json"

    headers = {
        "User-Agent": SEC_USER_AGENT or "FinLensAI contact@example.com"
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            url,
            headers=headers
        )
        response.raise_for_status()
        return response.json()


async def get_sec_company_filings(cik: str):
    data = await get_sec_submissions(cik)

    recent = data.get(
        "filings", {}
    ).get(
        "recent", {}
    )

    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accession_numbers = recent.get("accessionNumber", [])
    primary_documents = recent.get("primaryDocument", [])

    filings = []

    for index, form in enumerate(forms):
        if form not in ["10-K", "10-Q", "20-F", "40-F"]:
            continue

        accession = accession_numbers[index].replace("-", "")
        document = primary_documents[index]

        cik_number = str(cik).lstrip("0")

        filing_url = (
            f"https://www.sec.gov/Archives/edgar/data/"
            f"{cik_number}/{accession}/{document}"
        )

        filings.append({
            "form": form,
            "filing_date": dates[index],
            "document": document,
            "url": filing_url
        })

    return filings



# ============================================================
# SEC API ENDPOINTS
# ============================================================

@app.get("/api/sec/search")
async def api_sec_search(company: str):

    if not company.strip():
        raise HTTPException(
            status_code=400,
            detail="Company name is required"
        )

    try:
        results = await search_sec_company(company.strip())

        return {
            "success": True,
            "company": company,
            "total": len(results),
            "results": results
        }

    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"SEC API error: {str(e)}"
        )


@app.get("/api/sec/filings/{cik}")
async def api_sec_filings(cik: str):

    if not cik.isdigit() or len(cik) > 10:
        raise HTTPException(
            status_code=400,
            detail="Invalid SEC CIK number"
        )

    try:
        filings = await get_sec_company_filings(cik)

        return {
            "success": True,
            "cik": cik.zfill(10),
            "total": len(filings),
            "filings": filings
        }

    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"SEC API error: {str(e)}"
        )


# ============================================================
# SEC HTML FILING - RAG INGESTION
# ============================================================


async def ingest_sec_filing(filing_url: str, filename: str):

    if not SEC_USER_AGENT:
        raise HTTPException(
            status_code=500,
            detail="SEC_USER_AGENT missing in .env"
        )

    headers = {
        "User-Agent": SEC_USER_AGENT,
        "Accept-Encoding": "gzip, deflate"
    }

    safe_name = safe_filename(filename)

    if not safe_name.lower().endswith(".html"):
        safe_name += ".html"

    output_path = DOWNLOAD_DIR / safe_name

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=60,
        headers=headers
    ) as client:

        response = await client.get(filing_url)
        response.raise_for_status()

    soup = BeautifulSoup(response.content, "html.parser")

    # Remove unnecessary HTML elements
    for element in soup([
        "script",
        "style",
        "ix:header",
        "ix:hidden"
    ]):
        element.decompose()

    # Find actual SEC Item links in the filing
    item_links = []

    for anchor in soup.find_all("a", href=True):

        anchor_text = anchor.get_text(" ", strip=True)

        if re.match(
            r"^Item\s+\d+[A-Z]?\.$",
            anchor_text,
            re.IGNORECASE
        ):

            target_id = anchor["href"].lstrip("#")

            if target_id:
                item_links.append({
                    "label": anchor_text,
                    "target_id": target_id
                })

    # Remove duplicate targets
    unique_items = []
    seen_targets = set()

    for item in item_links:
        if item["target_id"] not in seen_targets:
            seen_targets.add(item["target_id"])
            unique_items.append(item)

    if not unique_items:
        raise ValueError(
            "SEC Item navigation anchors were not found"
        )

    target_ids = {
        item["target_id"] for item in unique_items
    }

    page_data = []
    section_names = []

    # Extract content between consecutive SEC Item anchors
    for item in unique_items:

        target = soup.find(id=item["target_id"])

        if target is None:
            continue

        blocks = []

        for sibling in target.next_siblings:

            if not getattr(sibling, "name", None):
                continue

            # Stop when the next main SEC Item begins
            sibling_id = sibling.get("id")

            if sibling_id in target_ids:
                break

            text = sibling.get_text(" ", strip=True)

            if len(text) < 30:
                continue

            blocks.append(text)

        if not blocks:
            continue

        # Extract readable section heading
        first_text = blocks[0]

        match = re.match(
            r"^(Item\s+\d+[A-Z]?\.)\s*(.*)$",
            first_text,
            re.IGNORECASE
        )

        if match and match.group(2):
            section_name = (
                match.group(1) + " " + match.group(2)
            )
        else:
            section_name = item["label"]

        section_name = section_name[:150]
        section_names.append(section_name)

        for block_text in blocks:

            page_data.append({
                "page": section_name,
                "text": block_text
            })

    if not page_data:
        raise ValueError(
            "No readable SEC filing sections were extracted"
        )

    # Save original SEC filing
    output_path.write_bytes(response.content)

    # Create RAG chunks with SEC section labels
    chunks = create_chunks(
        page_data,
        safe_name
    )

    if not chunks:
        raise ValueError(
            "Could not create SEC filing chunks"
        )

    texts = [
        chunk["text"] for chunk in chunks
    ]

    embeddings = generate_embeddings(
        texts,
        "RETRIEVAL_DOCUMENT"
    )

    # Save embeddings and chunks
    save_rag_index(
        safe_name,
        embeddings,
        chunks
    )

    RAG_INDEXES[safe_name] = {
        "embeddings": embeddings,
        "chunks": chunks
    }

    return {
        "success": True,
        "filename": safe_name,
        "sections": len(section_names),
        "section_names": section_names,
        "chunks": len(chunks),
        "vectors": len(embeddings),
        "rag_ready": True
    }


# ============================================================
# SEC FILING INGESTION API
# ============================================================

class SECFilingIngestRequest(BaseModel):
    url: str
    filename: str


@app.post("/api/sec/ingest")
async def api_sec_ingest(request: SECFilingIngestRequest):

    if not request.url.startswith("https://www.sec.gov/Archives/edgar/data/"):
        raise HTTPException(
            status_code=400,
            detail="Only official SEC filing URLs are allowed"
        )

    try:
        result = await ingest_sec_filing(
            request.url,
            request.filename
        )

        return result

    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"SEC download error: {str(e)}"
        )

    except Exception as e:
        print("SEC INGESTION ERROR:", repr(e))

        raise HTTPException(
            status_code=500,
            detail=f"{type(e).__name__}: {str(e)}"
        )

