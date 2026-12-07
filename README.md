# FinLens AI

**Financial Intelligence, Powered by AI**

🚀 **Live Demo:** https://finlens-ai-web.onrender.com

An AI-powered financial document analysis platform using RAG, Gemini AI, and source-page citations.# FinLens AI 💹

### Financial Intelligence, Powered by AI

FinLens AI is an AI-powered financial document analysis platform that helps users discover, process, and analyze financial reports using Generative AI and Retrieval-Augmented Generation (RAG).

Instead of manually searching through lengthy financial documents, users can ask questions and receive context-based answers with source page references.

## ✨ Features

- **Financial Document Discovery:** Discover financial reports from Investor Relations websites.
- **PDF Processing:** Download and extract text from financial documents.
- **AI-Powered Analysis:** Ask questions about financial reports using Gemini.
- **RAG-Based Retrieval:** Retrieve relevant document sections to generate context-aware answers.
- **Source References:** Get page references to trace information back to the original document.
- **SEC Integration:** Search company information and SEC filings.
- **Document-Based Q&A:** Analyze financial information using uploaded or downloaded PDFs.

## 🛠️ Tech Stack

**Frontend**
- React
- TypeScript
- Vite
- CSS

**Backend**
- Python
- FastAPI
- Google Gemini API
- Sentence Transformers
- FAISS
- PyMuPDF
- Playwright

## 🏗️ Project Structure

```text
FinLens-AI/
├── backend/
│   ├── app/
│   │   └── main.py
│   └── tests/
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
├── .gitignore
└── Start-FinLens.bat
```

## 🚀 Getting Started

### Prerequisites
- Python 3.12
- Node.js and npm
- Google Gemini API key

### 1. Clone the repository

```bash
git clone https://github.com/shakshiraj501-ui/FinLens-AI.git
cd FinLens-AI
```

### 2. Configure the backend

Open the backend directory:

```bash
cd backend
```

Create and activate a Python virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the backend dependencies according to the project's dependency configuration.

Configure your Gemini API key in the backend `.env` file. Never upload API keys or secrets to GitHub.

Start the backend:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend API documentation:

http://127.0.0.1:8000/docs

### 3. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite, usually:

http://localhost:5173/

## 🎯 Project Goal

The goal of FinLens AI is to make financial document research faster, easier, and more accessible through AI-powered document understanding and source-grounded answers.

## 👩‍💻 Developer

**Sakshi Kumari**

- GitHub: [@shakshiraj501-ui](https://github.com/shakshiraj501-ui)

---

*Built with Python, React, and Generative AI.*
