import { useMemo, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.DEV
  ? "http://127.0.0.1:8000"
  : "https://finlens-ai-backend-59q0.onrender.com";interface FinancialDocument {
  title: string;
  url: string;
  type: string;
  filename?: string;
}
interface ChatSource {
  filename: string;
  page: number;
  score: number;
  preview: string;
}
interface ChatResponse {
  success: boolean;
  answer?: string;
  sources?: ChatSource[];
  model?: string;
  error?: string;
}
interface ScrapeResponse {
  count?: number;
  pdfs: FinancialDocument[];
  message?: string;
}

type Tab = "Overview" | "Documents" | "AI Analyst" | "Compare Reports" | "Insights" | "Settings";

function App() {
  const [activeTab, setActiveTab] = useState<Tab>("Overview");
  const [showWelcome, setShowWelcome] = useState(true);
  const [url, setUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ScrapeResponse | null>(null);
  const [error, setError] = useState("");
  const [selectedDocument, setSelectedDocument] = useState<FinancialDocument | null>(null);
  const [activeFilename, setActiveFilename] = useState("");
  const [documentLoading, setDocumentLoading] = useState(false);
  const [ragReady, setRagReady] = useState(false);
  const [readyDocuments, setReadyDocuments] = useState<FinancialDocument[]>([]);
  const [selectedFilenames, setSelectedFilenames] = useState<string[]>([]);
  const [chatQuestion, setChatQuestion] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState("");
  const [chatResult, setChatResult] = useState<ChatResponse | null>(null);
  const [filter, setFilter] = useState("");

  const navItems: { label: Tab; icon: string; hint: string }[] = [
    { label: "Overview", icon: "◫", hint: "Workspace summary" },
    { label: "Documents", icon: "▤", hint: "Discover and index PDFs" },
    { label: "AI Analyst", icon: "✧", hint: "Ask questions with sources" },
    { label: "Compare Reports", icon: "⇄", hint: "Compare up to 5 reports" },
    { label: "Insights", icon: "◷", hint: "Analysis activity" },
    { label: "Settings", icon: "⚙", hint: "Workspace preferences" },
  ];

  const discoveredDocs = result?.pdfs ?? [];
  const allDocs = useMemo(() => {
    const map = new Map<string, FinancialDocument>();
    [...readyDocuments, ...discoveredDocs].forEach((doc) => map.set(doc.filename || doc.url, doc));
    return Array.from(map.values());
  }, [readyDocuments, discoveredDocs]);
  const filteredDocs = allDocs.filter((doc) =>
    `${doc.title} ${doc.type}`.toLowerCase().includes(filter.toLowerCase())
  );

  const handleStartAnalysis = async () => {
    if (!url.trim()) {
      setError("Please enter an Investor Relations website URL.");
      return;
    }
    setLoading(true);
    setError("");
    setChatError("");
    try {
      const response = await fetch(`${API_BASE}/api/scrape`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: url.trim() }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data?.detail || data?.error || "Website scraping failed.");
      const raw = (Array.isArray(data?.pdfs) ? data.pdfs : Array.isArray(data?.documents) ? data.documents : []) as any[];
      const pdfs: FinancialDocument[] = raw.map((item) => ({
        title: item.title || item.filename || item.name || "Untitled PDF",
        url: item.url || item.pdf_url || item.link || "",
        type: item.type || item.category || "financial document",
      })).filter((item) => item.url);
      setResult({
        count: typeof data?.count === "number" ? data.count : pdfs.length,
        pdfs,
        message: data?.message || (pdfs.length ? "Financial documents discovered successfully." : "No PDF documents were returned."),
      });
      setShowWelcome(false);
      setActiveTab("Documents");
      if (!pdfs.length) setError("The website was reached, but no PDF documents were returned.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to connect to the backend.");
    } finally {
      setLoading(false);
    }
  };

  const handleAnalyzeDocument = async (document: FinancialDocument) => {
    setDocumentLoading(true);
    setRagReady(false);
    setError("");
    setChatError("");
    setChatResult(null);
    try {
      let filename = "";
      try {
        filename = decodeURIComponent(new URL(document.url).pathname.split("/").pop() || "");
      } catch { filename = ""; }
      if (!filename || !filename.toLowerCase().endsWith(".pdf")) filename = `${document.title}.pdf`;
      const params = new URLSearchParams({ url: document.url, filename });
      const response = await fetch(`${API_BASE}/api/download-pdf?${params.toString()}`, { method: "POST" });
      const data = await response.json();
      if (!response.ok || !data.success) throw new Error(data.error || "Unable to download the financial document.");
      if (!data.rag_ready) throw new Error("Document downloaded, but RAG indexing is not ready.");
      const readyDoc = { ...document, filename: data.filename };
      setRagReady(true);
      setReadyDocuments((prev) => [...prev.filter((item) => item.filename !== data.filename), readyDoc]);
      setSelectedDocument(readyDoc);
      setActiveFilename(data.filename);
      setSelectedFilenames([data.filename]);
      setChatQuestion("");
      setChatResult(null);
      setActiveTab("AI Analyst");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to prepare the document.");
    } finally {
      setDocumentLoading(false);
    }
  };

  const handleAskQuestion = async () => {
    const names = selectedFilenames.length ? selectedFilenames : activeFilename ? [activeFilename] : [];
    if (!names.length) { setChatError("Please analyze and select a document first."); return; }
    if (names.length > 5) { setChatError("You can compare up to 5 documents at a time."); return; }
    if (!chatQuestion.trim()) { setChatError("Please enter a question."); return; }
    setChatLoading(true);
    setChatError("");
    setChatResult(null);
    try {
      const body = names.length >= 2
        ? { filenames: names, question: chatQuestion.trim() }
        : { filename: names[0], question: chatQuestion.trim() };
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data: ChatResponse = await response.json();
      if (!response.ok || !data.success) {
        const message = data.error || "AI analysis failed.";
        if (message.includes("429")) throw new Error("Gemini quota has been reached. Please try again later.");
        if (message.includes("503")) throw new Error("Gemini is temporarily unavailable. Please try again.");
        throw new Error(message);
      }
      setChatResult({ ...data, sources: Array.isArray(data.sources) ? data.sources : [] });
    } catch (e) {
      setChatError(e instanceof Error ? e.message : "Unable to get an AI response.");
    } finally {
      setChatLoading(false);
    }
  };

  const resetSearch = () => {
    setUrl("");
    setResult(null);
    setError("");
    setSelectedDocument(null);
    setActiveFilename("");
    setRagReady(false);
    setSelectedFilenames([]);
    setChatQuestion("");
    setChatResult(null);
    setChatError("");
    setShowWelcome(true);
    setActiveTab("Overview");
  };

  const toggleFile = (filename: string) => {
    setSelectedFilenames((prev) => {
      if (prev.includes(filename)) return prev.filter((name) => name !== filename);
      if (prev.length >= 5) {
        setChatError("You can compare up to 5 documents at a time.");
        return prev;
      }
      setChatError("");
      return [...prev, filename];
    });
  };

  
  if (showWelcome) {
    return (
      <div className="welcome-screen">
        <div className="welcome-brand">
          <div className="welcome-logo">◈</div>
          <div>
            <strong>FinLens<span> AI</span></strong>
            <small>FINANCIAL INTELLIGENCE</small>
          </div>
        </div>

        <div className="welcome-content">
          <div className="welcome-eyebrow">YOUR FINANCIAL RESEARCH STARTS HERE</div>

          <h1>
            Financial clarity.
            <br />
            <span>Powered by AI.</span>
          </h1>

          <p>
            Discover company reports, analyze financial documents
            and turn complex data into actionable intelligence.
          </p>

          <div className="welcome-form">
            <label>INVESTOR RELATIONS WEBSITE</label>

            <div className="welcome-input">
              <span>↗</span>
              <input
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                onKeyDown={(e) =>
                  e.key === "Enter" && void handleStartAnalysis()
                }
                placeholder="https://investor.company.com"
                disabled={loading}
              />
            </div>

            <button
              className="primary-btn welcome-start-btn"
              onClick={() => void handleStartAnalysis()}
              disabled={loading}
            >
              {loading ? "Discovering financial reports..." : "Start Analysis →"}
            </button>

            {error && <div className="alert-error">{error}</div>}
          </div>

          <div className="welcome-features">
            <span>◈ PDF Discovery</span>
            <span>✧ AI Analysis</span>
            <span>⇄ Report Comparison</span>
          </div>
        </div>

        <div className="welcome-footer">
          FinLens AI · Financial Intelligence, Powered by AI
        </div>
      </div>
    );
  }
return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">◈</div>
          <div><strong>FinLens<span> AI</span></strong><small>FINANCIAL INTELLIGENCE</small></div>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="side-nav">
          {navItems.map((item) => (
            <button key={item.label} className={`nav-item ${activeTab === item.label ? "active" : ""}`} onClick={() => setActiveTab(item.label)}>
              <span className="nav-icon">{item.icon}</span><span>{item.label}</span>
              {item.label === "Documents" && readyDocuments.length > 0 && <em>{readyDocuments.length}</em>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="system-card"><span className="status-dot" /><div><b>AI systems operational</b><small>Gemini · RAG engine</small></div></div>
          <div className="profile-row"><div className="avatar">S</div><div><b>My Workspace</b><small>Personal account</small></div><span className="profile-more">···</span></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> <b>{activeTab}</b></div>
          <div className="topbar-right"><span className="live-indicator"><i /> SYSTEM LIVE</span><div className="top-avatar">S</div></div>
        </header>

        <div className="page-content">
          {activeTab === "Overview" && <>
            <section className="welcome-row">
              <div><div className="eyebrow">YOUR FINANCIAL COMMAND CENTER</div><h1>Good evening<span className="accent">.</span></h1><p>Turn company reports into clear, actionable intelligence.</p></div>
              <button className="primary-btn" onClick={() => setActiveTab("Documents")}>＋ New analysis</button>
            </section>
            <section className="metric-grid">
              <div className="metric-card"><div className="metric-top"><span>DISCOVERED REPORTS</span><b className="metric-icon">▤</b></div><strong>{result?.count ?? discoveredDocs.length}</strong><small>From your latest website search</small><div className="metric-foot"><span className="tiny-dot blue" /> Document discovery</div></div>
              <div className="metric-card"><div className="metric-top"><span>INDEXED DOCUMENTS</span><b className="metric-icon">◫</b></div><strong>{readyDocuments.length}</strong><small>Ready for AI-powered questions</small><div className="metric-foot"><span className="tiny-dot green" /> RAG indexed</div></div>
              <div className="metric-card"><div className="metric-top"><span>AI ENGINE</span><b className="metric-icon">✧</b></div><strong className="metric-word">Gemini AI</strong><small>Powered financial analysis</small><div className="metric-foot"><span className="tiny-dot green" /> Connected to backend</div></div>
              <div className="metric-card"><div className="metric-top"><span>REPORT COMPARISON</span><b className="metric-icon">⇄</b></div><strong>5</strong><small>Maximum reports per comparison</small><div className="metric-foot"><span className="tiny-dot violet" /> Multi-document RAG</div></div>
            </section>
            <section className="overview-grid">
              <div className="panel source-panel">
                <div className="panel-heading"><div><div className="eyebrow">GET STARTED</div><h2>Analyze a company</h2><p>Enter an Investor Relations website to discover financial reports.</p></div><span className="panel-symbol">↗</span></div>
                <label className="field-label">INVESTOR RELATIONS URL</label>
                <div className="url-entry"><span>↗</span><input value={url} onChange={(e) => setUrl(e.target.value)} onKeyDown={(e) => e.key === "Enter" && void handleStartAnalysis()} placeholder="https://investor.company.com" disabled={loading} /></div>
                <button className="primary-btn full-btn" onClick={() => void handleStartAnalysis()} disabled={loading}>{loading ? "Discovering reports..." : "Discover financial reports  →"}</button>
                <div className="helper-line"><span className="tiny-dot green" /> Supports public Investor Relations websites</div>
              </div>
              <div className="panel activity-panel">
                <div className="eyebrow">WORKFLOW</div><h2>From documents to decisions</h2>
                <div className="workflow-list">
                  <div className="workflow-step"><span>01</span><div><b>Discover reports</b><small>Find public financial PDFs</small></div><i>↗</i></div>
                  <div className="workflow-step"><span>02</span><div><b>Prepare with RAG</b><small>Extract text and index pages</small></div><i>⌁</i></div>
                  <div className="workflow-step"><span>03</span><div><b>Ask or compare</b><small>Get answers with source pages</small></div><i>✧</i></div>
                </div>
              </div>
            </section>
            <section className="bottom-grid">
              <div className="panel"><div className="section-heading"><div><div className="eyebrow">RECENT DOCUMENTS</div><h2>Your indexed library</h2></div><button className="text-btn" onClick={() => setActiveTab("Documents")}>View library →</button></div>
                {readyDocuments.length ? readyDocuments.slice(-4).reverse().map((doc) => <div className="mini-doc" key={doc.filename}><span className="pdf-icon">PDF</span><div><b>{doc.title}</b><small>{doc.filename}</small></div><span className="ready-pill">READY</span></div>) : <div className="empty-state"><span>▤</span><b>No indexed reports yet</b><small>Discover a company website to get started.</small></div>}
              </div>
              <div className="panel insight-card"><div className="eyebrow">BUILT FOR RESEARCH</div><h2>Every answer has a source.</h2><p>FinLens retrieves relevant document passages and shows the source file and page number alongside AI answers.</p><div className="source-chip">⌕ &nbsp; Page-level citations</div></div>
            </section>
          </>}

          {activeTab === "Documents" && <>
            <section className="page-title-row"><div><div className="eyebrow">YOUR RESEARCH LIBRARY</div><h1>Documents<span className="accent">.</span></h1><p>Discover, prepare and manage company financial reports.</p></div><button className="ghost-btn" onClick={resetSearch}>↺ Reset workspace</button></section>
            <div className="panel discovery-panel"><div className="eyebrow">DISCOVER NEW DOCUMENTS</div><h2>Connect an Investor Relations website</h2><div className="url-entry"><span>↗</span><input value={url} onChange={(e) => setUrl(e.target.value)} onKeyDown={(e) => e.key === "Enter" && void handleStartAnalysis()} placeholder="Paste Investor Relations URL..." disabled={loading} /><button className="primary-btn" onClick={() => void handleStartAnalysis()} disabled={loading}>{loading ? "Searching..." : "Discover PDFs →"}</button></div></div>
            {error && <div className="alert-error">{error}</div>}
            <div className="section-heading library-heading"><div><div className="eyebrow">DOCUMENT LIBRARY</div><h2>Available reports <span className="count-pill">{allDocs.length}</span></h2></div><input className="search-input" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="⌕  Search documents..." /></div>
            {filteredDocs.length ? <div className="document-grid">{filteredDocs.map((doc, i) => <article className="library-card" key={doc.filename || doc.url || i}><div className="library-card-top"><span className="pdf-icon">PDF</span><span className={doc.filename ? "ready-pill" : "new-pill"}>{doc.filename ? "RAG READY" : "DISCOVERED"}</span></div><h3>{doc.title}</h3><p>{(doc.type || "financial document").replaceAll("_", " ")}</p><div className="library-card-actions"><a href={doc.url} target="_blank" rel="noreferrer" className="ghost-btn">Open PDF ↗</a><button className="primary-btn" onClick={() => void handleAnalyzeDocument(doc)} disabled={documentLoading}>{documentLoading ? "Preparing..." : doc.filename ? "Re-index" : "Analyze →"}</button></div></article>)}</div> : <div className="panel empty-library"><span>▤</span><h3>No documents to display</h3><p>Enter an Investor Relations URL above to discover financial reports.</p></div>}
          </>}

          {activeTab === "AI Analyst" && <>
            <section className="page-title-row"><div><div className="eyebrow">ASK YOUR FINANCIAL DATA</div><h1>AI Analyst<span className="accent">.</span></h1><p>Ask questions and get grounded answers with source-page citations.</p></div><span className="live-indicator"><i /> GEMINI CONNECTED</span></section>
            <div className="analyst-layout">
              <section className="panel analyst-main"><div className="section-heading"><div><div className="eyebrow">ANALYSIS SESSION</div><h2>Ask your documents</h2></div><span className={ragReady ? "ready-pill" : "new-pill"}>{ragReady ? "RAG READY" : "AWAITING DOCUMENT"}</span></div>
                {selectedDocument && <div className="selected-doc-banner"><span className="pdf-icon">PDF</span><div><b>{selectedDocument.title}</b><small>{activeFilename}</small></div></div>}
                <div className="field-label">YOUR QUESTION</div><textarea className="question-box" value={chatQuestion} onChange={(e) => setChatQuestion(e.target.value)} placeholder="Example: What were the key revenue trends and major risks mentioned in this report?" disabled={chatLoading} />
                <div className="question-footer"><small>Tip: Ask specific questions about revenue, expenses, risks or performance.</small><button className="primary-btn" onClick={() => void handleAskQuestion()} disabled={chatLoading}>{chatLoading ? "Analyzing..." : "Ask FinLens AI  →"}</button></div>
                {chatError && <div className="alert-error">{chatError}</div>}
                {chatResult?.answer && <div className="answer-card"><div className="answer-title"><span>✧ &nbsp; AI RESPONSE</span>{chatResult.model && <small>{chatResult.model}</small>}</div><div className="answer-copy">{chatResult.answer}</div>{(chatResult.sources || []).length > 0 && <div className="sources-area"><div className="eyebrow">SOURCE PAGES</div>{chatResult.sources!.map((source, i) => <div className="source-row" key={`${source.filename}-${source.page}-${i}`}><div><b>{source.filename}</b><small>Page {source.page} · Retrieval score {Number(source.score).toFixed(3)}</small></div><p>{source.preview}</p></div>)}</div>}</div>}
              </section>
              <aside className="panel analyst-side"><div className="eyebrow">INDEXED DOCUMENTS</div><h2>Choose a report</h2><p>Select one document for Q&A, or select multiple for comparison.</p>{readyDocuments.length ? readyDocuments.map((doc) => <label className="select-doc-row" key={doc.filename}><input type="checkbox" checked={selectedFilenames.includes(doc.filename || "")} onChange={() => toggleFile(doc.filename || "")} /><span className="pdf-icon">PDF</span><span><b>{doc.title}</b><small>RAG indexed</small></span></label>) : <div className="small-empty">No indexed documents yet. Go to Documents and click Analyze on a PDF.</div>}<div className="selection-count">{selectedFilenames.length} selected · maximum 5</div><button className="text-btn" onClick={() => setActiveTab("Documents")}>Go to documents →</button></aside>
            </div>
          </>}

          {activeTab === "Compare Reports" && <>
            <section className="page-title-row"><div><div className="eyebrow">MULTI-DOCUMENT INTELLIGENCE</div><h1>Compare reports<span className="accent">.</span></h1><p>Ask one question across up to five indexed financial documents.</p></div><span className="count-pill">{selectedFilenames.length} / 5 selected</span></section>
            <div className="compare-layout"><section className="panel"><div className="eyebrow">STEP 01</div><h2>Select reports to compare</h2><p className="muted-copy">Only documents prepared and indexed with RAG are available here.</p>{readyDocuments.length ? readyDocuments.map((doc) => <label className="compare-select-row" key={doc.filename}><input type="checkbox" checked={selectedFilenames.includes(doc.filename || "")} onChange={() => toggleFile(doc.filename || "")} /><span className="pdf-icon">PDF</span><span><b>{doc.title}</b><small>{doc.filename}</small></span><span className="ready-pill">READY</span></label>) : <div className="small-empty">No indexed reports yet. Analyze PDFs in the Documents section first.</div>}</section><section className="panel"><div className="eyebrow">STEP 02</div><h2>Ask a comparison question</h2><textarea className="question-box compare-question" value={chatQuestion} onChange={(e) => setChatQuestion(e.target.value)} placeholder="Example: Compare revenue, operating expenses and net income across these reports." /><button className="primary-btn full-btn" disabled={chatLoading || selectedFilenames.length < 2} onClick={() => void handleAskQuestion()}>{chatLoading ? "Comparing..." : "Compare selected reports  ⇄"}</button><small className="muted-copy">Select at least 2 and no more than 5 reports.</small>{chatError && <div className="alert-error">{chatError}</div>}</section></div>
            {chatResult?.answer && <div className="panel answer-card compare-answer"><div className="answer-title"><span>✧ &nbsp; COMPARISON RESULT</span>{chatResult.model && <small>{chatResult.model}</small>}</div><div className="answer-copy">{chatResult.answer}</div>{(chatResult.sources || []).map((s, i) => <div className="source-row" key={`${s.filename}-${s.page}-${i}`}><b>{s.filename} · Page {s.page}</b><p>{s.preview}</p></div>)}</div>}
          </>}

          {activeTab === "Insights" && <>
            <section className="page-title-row"><div><div className="eyebrow">RESEARCH ACTIVITY</div><h1>Insights<span className="accent">.</span></h1><p>A quick view of your current analysis workspace.</p></div></section>
            <div className="metric-grid"><div className="metric-card"><div className="metric-top"><span>DISCOVERED</span><b className="metric-icon">▤</b></div><strong>{result?.count ?? discoveredDocs.length}</strong><small>Reports from latest search</small></div><div className="metric-card"><div className="metric-top"><span>INDEXED</span><b className="metric-icon">◫</b></div><strong>{readyDocuments.length}</strong><small>Reports ready for retrieval</small></div><div className="metric-card"><div className="metric-top"><span>SELECTED</span><b className="metric-icon">⇄</b></div><strong>{selectedFilenames.length}</strong><small>Reports selected for comparison</small></div></div>
            <div className="panel insight-card large-insight"><div className="eyebrow">HOW TO READ YOUR RESULTS</div><h2>Evidence-first financial analysis</h2><p>FinLens AI uses indexed document passages to answer your questions. Review the cited source filename and page number, and verify important figures against the original report before relying on them.</p><button className="primary-btn" onClick={() => setActiveTab("AI Analyst")}>Open AI Analyst →</button></div>
          </>}

          {activeTab === "Settings" && <>
            <section className="page-title-row"><div><div className="eyebrow">WORKSPACE CONFIGURATION</div><h1>Settings<span className="accent">.</span></h1><p>Technical information about this FinLens AI workspace.</p></div></section>
            <div className="settings-grid"><div className="panel"><div className="eyebrow">BACKEND SERVICE</div><h2>API connection</h2><p className="muted-copy">FinLens AI backend endpoint used by this dashboard.</p><div className="setting-value">{API_BASE}</div><span className="ready-pill">CONFIGURED</span></div><div className="panel"><div className="eyebrow">AI PROVIDER</div><h2>Gemini AI</h2><p className="muted-copy">Used for document-grounded question answering and comparison.</p><span className="ready-pill">BACKEND CONFIGURED</span></div><div className="panel"><div className="eyebrow">RETRIEVAL</div><h2>RAG document indexing</h2><p className="muted-copy">Documents are prepared by the backend before they can be queried.</p><span className="ready-pill">SOURCE CITATIONS ENABLED</span></div></div>
          </>}
          {error && activeTab !== "Documents" && <div className="alert-error global-error">{error}</div>}
          <footer className="app-footer"><span>◈ FinLens AI</span><span>Financial Intelligence, Powered by AI.</span><span>Built for evidence-led research</span></footer>
        </div>
      </main>
    </div>
  );
}

export default App;
