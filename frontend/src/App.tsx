
import { useState } from "react";
import "./App.css";

const API_BASE = "https://finlens-ai-backend-59q0.onrender.com";
/* =========================================================
   TYPES
========================================================= */

interface FinancialDocument {
  title: string;
  url: string;
  type: string;
  filename?: string;
}

interface ScrapeResponse {
  source_url?: string;
  final_url?: string;
  method?: string;
  count?: number;
  pdfs: FinancialDocument[];
  message?: string;
}

interface DownloadResponse {
  success: boolean;
  filename: string;
  size?: number;
  pages?: number;
  text_length?: number;
  preview?: string;
  rag_ready?: boolean;
  chunks?: number;
  vectors?: number;
  error?: string;
}

interface ChatSource {
  filename: string;
  page: number;
  score: number;
  preview: string;
}

interface ChatResponse {
  success: boolean;
  question?: string;
  filename?: string;
  answer?: string;
  sources?: ChatSource[];
  context_used?: boolean;
  rag?: boolean;
  model?: string;
  error?: string;
}

/* =========================================================
   APP
========================================================= */

function App() {
  /* -------------------------------------------------------
     URL / SCRAPE STATE
  ------------------------------------------------------- */

  const [url, setUrl] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);

  const [result, setResult] =
    useState<ScrapeResponse | null>(null);

  const [error, setError] = useState<string>("");

  /* -------------------------------------------------------
     DOCUMENT STATE
  ------------------------------------------------------- */

  const [selectedDocument, setSelectedDocument] =
    useState<FinancialDocument | null>(null);

  const [activeFilename, setActiveFilename] =
    useState<string>("");

  const [documentLoading, setDocumentLoading] =
    useState<boolean>(false);
const [ragReady, setRagReady] = useState<boolean>(false);
  const [readyDocuments, setReadyDocuments] =
    useState<FinancialDocument[]>([]);

  const [selectedFilenames, setSelectedFilenames] =
    useState<string[]>([]);
  /* -------------------------------------------------------
     CHAT STATE
  ------------------------------------------------------- */

  const [chatQuestion, setChatQuestion] =
    useState<string>("");

  const [chatLoading, setChatLoading] =
    useState<boolean>(false);

  const [chatError, setChatError] =
    useState<string>("");

  const [chatResult, setChatResult] =
    useState<ChatResponse | null>(null);

  /* =======================================================
     START ANALYSIS / SCRAPE
  ======================================================= */

  const handleStartAnalysis = async (): Promise<void> => {
    if (!url.trim()) {
      setError(
        "Please enter an Investor Relations website URL."
      );
      return;
    }

    setLoading(true);
    setError("");

    setResult(null);
    setSelectedDocument(null);
    setActiveFilename("");

    setChatQuestion("");
    setChatError("");
    setChatResult(null);

    try {
      const response = await fetch(
        `${API_BASE}/api/scrape`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            url: url.trim(),
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data?.detail ||
            data?.error ||
            "Website scraping failed."
        );
      }

      /*
        Some backend responses may not contain pdfs.
        Never allow undefined.map() to crash React.
      */

      const rawDocuments = (
  Array.isArray(data?.pdfs)
    ? data.pdfs
    : Array.isArray(data?.documents)
    ? data.documents
    : []
) as Array<{
  title?: string;
  filename?: string;
  filenames?: string[];
  name?: string;
  url?: string;
  pdf_url?: string;
  link?: string;
  type?: string;
  category?: string;
}>;

const safePdfs: FinancialDocument[] = rawDocuments
  .map((item) => ({
    title:
      item.title ||
      item.filename ||
      item.name ||
      "Untitled PDF",
    url:
      item.url ||
      item.pdf_url ||
      item.link ||
      "",
    type:
      item.type ||
      item.category ||
      "financial document",
  }))
  .filter((item) => item.url.length > 0);      const safeResult: ScrapeResponse = {
        source_url: data?.source_url || url.trim(),
        final_url: data?.final_url || "",
        method: data?.method || "",
        count:
          typeof data?.count === "number"
            ? data.count
            : safePdfs.length,
        pdfs: safePdfs,
        message:
          data?.message ||
          (safePdfs.length > 0
            ? "Financial documents discovered successfully."
            : "No PDF documents were returned by the backend."),
      };

      setResult(safeResult);

      if (safePdfs.length === 0) {
        setError(
          "The website was reached, but no PDF documents were returned."
        );
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the backend."
      );
    } finally {
      setLoading(false);
    }
  };

  /* =======================================================
     DOWNLOAD / PREPARE DOCUMENT
  ======================================================= */

  const handleAnalyzeDocument = async (
    document: FinancialDocument
  ): Promise<void> => {
    setDocumentLoading(true);
    setRagReady(false);

    setError("");
    setChatError("");
    setChatResult(null);

    try {
      let filename = "";

      /*
        First try filename from the PDF URL.
      */

      try {
        const pathname =
          new URL(document.url).pathname;

        const lastPart =
          pathname.split("/").pop() || "";

        filename = decodeURIComponent(lastPart);
      } catch {
        filename = "";
      }

      /*
        Fallback to title.
      */

      if (
        !filename ||
        !filename.toLowerCase().endsWith(".pdf")
      ) {
        filename = `${document.title}.pdf`;
      }

      const params = new URLSearchParams({
        url: document.url,
        filename,
      });

      const response = await fetch(
        `${API_BASE}/api/download-pdf?${params.toString()}`,
        {
          method: "POST",
        }
      );

      const data: DownloadResponse =
        await response.json();

      if (!response.ok || !data.success) {
        throw new Error(
          data.error ||
            "Unable to download the financial document."
        );
      }
      if (!data.rag_ready) {
  throw new Error(
    "Document downloaded, but RAG indexing is not ready."
  );
}

setRagReady(true);
      setReadyDocuments((previous) => {
        const updatedDocument: FinancialDocument = {
          ...document,
          filename: data.filename,
        };

        return [
          ...previous.filter(
            (item) => item.filename !== data.filename
          ),
          updatedDocument,
        ];
      });

      setSelectedDocument(document);

      setActiveFilename(data.filename);

      setChatQuestion("");

      setChatResult(null);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to prepare the document."
      );
    } finally {
      setDocumentLoading(false);
    }
  };

  /* =======================================================
     ASK AI
  ======================================================= */

  
  const handleAskQuestion = async (): Promise<void> => {
    const filenamesToUse =
      selectedFilenames.length >= 2
        ? selectedFilenames
        : selectedFilenames.length === 1
          ? selectedFilenames
          : activeFilename
            ? [activeFilename]
            : [];

    if (filenamesToUse.length === 0) {
      setChatError("Please select a document first.");
      return;
    }

    if (filenamesToUse.length > 5) {
      setChatError("You can compare up to 5 documents at a time.");
      return;
    }

    if (!chatQuestion.trim()) {
      setChatError("Please enter a question.");
      return;
    }

    setChatLoading(true);
    setChatError("");
    setChatResult(null);

    try {
      const requestBody =
        filenamesToUse.length >= 2
          ? {
              filenames: filenamesToUse,
              question: chatQuestion.trim(),
            }
          : {
              filename: filenamesToUse[0],
              question: chatQuestion.trim(),
            };

      const response = await fetch(
        `${API_BASE}/api/chat`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(requestBody),
        }
      );

      const data: ChatResponse = await response.json();

      if (!response.ok || !data.success) {
        const backendError =
          data.error || "AI analysis failed.";

        if (backendError.includes("503")) {
          throw new Error(
            "Gemini is temporarily unavailable. Please try again."
          );
        }

        if (backendError.includes("429")) {
          throw new Error(
            "Gemini quota has been reached. Please try again later."
          );
        }

        throw new Error(backendError);
      }

      setChatResult({
        ...data,
        sources: Array.isArray(data.sources)
          ? data.sources
          : [],
      });
    } catch (err) {
      setChatError(
        err instanceof Error
          ? err.message
          : "Unable to get an AI response."
      );
    } finally {
      setChatLoading(false);
    }
  };
  const handleNewSearch = (): void => {
    setUrl("");
    setError("");
    setResult(null);
    setSelectedDocument(null);
    setActiveFilename("");
    setRagReady(false);
    setSelectedFilenames([]);
    setChatQuestion("");
    setChatError("");
    setChatResult(null);
  };

  /* =======================================================
     RENDER
  ======================================================= */

  return (
    <div className="landing-page">

      {/* Background */}
      <div className="purple-glow glow-one"></div>

      <div className="purple-glow glow-two"></div>

      <div className="grid-background"></div>

      {/* Header */}
      <header className="landing-header">

        <button className="signin-btn">
          Sign In
        </button>

      </header>

      {/* Main */}
      <main className="hero">

        {/* Brand */}
        <div className="main-brand">

          <div className="main-brand-icon">
            ⌾
          </div>

          <h1 className="finlens-title">
            FinLens AI
          </h1>

        </div>

        {/* URL section */}
        <div className="url-section">

          <div className="url-box">

            <span className="link-icon">
              ↗
            </span>

            <input
              type="url"
              placeholder="Paste Investor Relations Website URL..."
              value={url}
              onChange={(e) =>
                setUrl(e.target.value)
              }
              disabled={loading}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  void handleStartAnalysis();
                }
              }}
            />

          </div>

          <button
            className="analysis-btn"
            onClick={() =>
              void handleStartAnalysis()
            }
            disabled={loading}
          >
            {loading
              ? "Scraping..."
              : "Start Analysis →"}
          </button>

        </div>

        {/* Tagline */}
        <p className="hero-tagline">
          Financial Intelligence, Powered by AI.
        </p>

        {/* General error */}
        {error && (
          <div className="scrape-error">
            {error}
          </div>
        )}

        {/* =================================================
            DOCUMENT RESULTS
        ================================================= */}

        {result && (
          <section className="documents-section">

            <div className="documents-header">

              <div>

                <p className="documents-label">
                  DISCOVERED DOCUMENTS
                </p>

                <h2>
                  {result.count || 0} Financial Document
                  {(result.count || 0) !== 1
                    ? "s"
                    : ""}{" "}
                  Found
                </h2>

                <p className="documents-message">
                  {result.message}
                </p>

              </div>

              <button
                className="new-search-btn"
                onClick={
                  handleNewSearch
                }
              >
                New Search
              </button>

            </div>

            {/* Safe array */}
            <div className="documents-list">

              {(result.pdfs ?? []).map(
                (document, index) => {

                  const isSelected =
                    selectedDocument?.url ===
                    document.url;

                  return (
                    <div
                      key={`${document.url}-${index}`}
                      className={`document-card ${
                        isSelected
                          ? "document-card-selected"
                          : ""
                      }`}
                    >

                      <div className="document-icon">
                        PDF
                      </div>

                      <div className="document-info">

                        <h3>
                          {document.title ||
                            "Financial Document"}
                        </h3>

                        <p>
                          {(document.type ||
                            "financial document"
                          ).replaceAll(
                            "_",
                            " "
                          )}
                        </p>

                      </div>

                      <div className="document-actions">

                        <a
                          href={document.url}
                          target="_blank"
                          rel="noreferrer"
                          className="document-open-btn"
                        >
                          Open
                        </a>

                        <button
                          className="document-analyze-btn"
                          onClick={() =>
                            void handleAnalyzeDocument(
                              document
                            )
                          }
                          disabled={
                            documentLoading
                          }
                        >
                          {documentLoading &&
                          isSelected
                            ? "Preparing..."
                            : "Analyze"}
                        </button>

                      </div>

                    </div>
                  );
                }
              )}

            </div>

            {/* No PDFs */}
            {(result.pdfs ?? []).length === 0 && (
              <div className="scrape-error">
                No PDF documents are available
                from this response.
              </div>
            )}

            {/* =================================================
                AI ANALYST
            ================================================= */}

            {selectedDocument && (
              <section className="chat-section">

                <div className="chat-header">

                  <div>

                    <p className="documents-label">
                      AI ANALYST
                    </p>

                    <h2>
                      Ask about this document
                    </h2>

                    <p className="chat-document-name">
                      {
                        selectedDocument.title
                      }
                    </p>

                  </div>

                 <div className="rag-status">
  {ragReady ? "RAG READY" : "RAG NOT READY"}
</div>

                </div>

               
                {/* MULTI-DOCUMENT COMPARISON */}
                {readyDocuments.length > 0 && (
                  <div className="comparison-section">

                    <p className="documents-label">
                      COMPARE FINANCIAL REPORTS
                    </p>

                    <p>
                      Select 2 to 5 indexed documents
                      to compare.
                    </p>

                    <div className="comparison-list">
                      {readyDocuments.map((document) => (
                        <label
                          key={document.filename}
                          className="comparison-item"
                        >
                          <input
                            type="checkbox"
                            checked={selectedFilenames.includes(
                              document.filename || ""
                            )}
                            onChange={(e) => {
                              const filename =
                                document.filename || "";

                              if (e.target.checked) {
                                if (selectedFilenames.length >= 5) {
                                  setChatError(
                                    "You can compare up to 5 documents."
                                  );
                                  return;
                                }

                                setSelectedFilenames((previous) => [
                                  ...previous,
                                  filename,
                                ]);
                                setChatError("");
                              } else {
                                setSelectedFilenames((previous) =>
                                  previous.filter(
                                    (item) => item !== filename
                                  )
                                );
                                setChatError("");
                              }
                            }}
                          />

                          <span>
                            {document.title}
                          </span>
                        </label>
                      ))}
                    </div>

                    <p>
                      Selected: {selectedFilenames.length} / 5
                    </p>

                  </div>
                )}
 {/* Question input */}
                <div className="chat-input-row">

                  <textarea
                    className="chat-input"
                    placeholder="Ask a financial question about this document..."
                    value={chatQuestion}
                    onChange={(e) =>
                      setChatQuestion(
                        e.target.value
                      )
                    }
                    onKeyDown={(e) => {

                      if (
                        e.key === "Enter" &&
                        !e.shiftKey
                      ) {
                        e.preventDefault();

                        void handleAskQuestion();
                      }

                    }}
                    disabled={chatLoading}
                  />

                  <button
                    className="ask-btn"
                    onClick={() =>
                      void handleAskQuestion()
                    }
                    disabled={chatLoading}
                  >
                    {chatLoading
  ? "Analyzing..."
  : selectedFilenames.length >= 2
    ? "Compare Documents →"
    : "Ask AI →"}
                  </button>

                </div>

                {/* Chat error */}
                {chatError && (
                  <div className="chat-error">
                    {chatError}
                  </div>
                )}

                {/* =================================================
                    AI ANSWER
                ================================================= */}

                {chatResult?.answer && (
                  <div className="answer-panel">

                    <div className="answer-heading">

                      <span>
                        AI ANSWER
                      </span>

                      {chatResult.model && (
                        <span className="model-badge">
                          {
                            chatResult.model
                          }
                        </span>
                      )}

                    </div>

                    <div className="answer-text">
                      {
                        chatResult.answer
                      }
                    </div>

                    {/* =================================================
                        SOURCES
                    ================================================= */}

                    {(
                      chatResult.sources ??
                      []
                    ).length > 0 && (

                      <div className="sources-section">

                        <div className="sources-title">
                          SOURCE PAGES
                        </div>

                        <div className="sources-list">

                          {(
                            chatResult.sources ??
                            []
                          ).map(
                            (
                              source,
                              index
                            ) => (

                              <div
                                key={`${source.filename}-${source.page}-${index}`}
                                className="source-card"
                              >

                                <div className="source-top">

                                  <span className="source-page">
                                    Page{" "}
                                    {
                                      source.page
                                    }
                                  </span>

                                  <span className="source-score">
                                    Score{" "}
                                    {Number(
                                      source.score
                                    ).toFixed(
                                      4
                                    )}
                                  </span>

                                </div>

                                <p>
                                  {
                                    source.preview
                                  }
                                </p>

                              </div>

                            )
                          )}

                        </div>

                      </div>

                    )}

                  </div>
                )}

              </section>
            )}

          </section>
        )}

      </main>

      {/* Decorative Lens */}
      <div className="lens-visual">

        <div className="lens-ring ring-one"></div>

        <div className="lens-ring ring-two"></div>

        <div className="lens-core"></div>

      </div>

    </div>
  );
}

export default App;