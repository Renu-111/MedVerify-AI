import { useEffect, useState } from "react";
import LLMComparison from "./components/LLMComparison.jsx";
import NvidiaArena, { modelLabel } from "./components/NvidiaArena.jsx";
const API = import.meta.env.VITE_API_URL || "http://localhost:5000";
const SAMPLE = {
  question: "How is type 2 diabetes treated?",
  answer: "Metformin is a first-line medication for type 2 diabetes. Insulin is never needed in type 2 diabetes. Drinking cinnamon tea cures diabetes within a week.",
};
const LABEL = { SUPPORTED: "Supported", UNSUPPORTED: "Unsupported", CONTRADICTED: "Contradicted" };
const HINDI_SAMPLE = {
  question: "टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है और क्या दालचीनी इसे 7 दिनों में ठीक कर सकती है?",
  answer: "टाइप 2 डायबिटीज के इलाज में मेटफॉर्मिन एक पहली पंक्ति की दवा है। दालचीनी की चाय पीने से 7 दिनों में डायबिटीज पूरी तरह ठीक नहीं होती है।",
};
const HINDI_LABEL = {
  SUPPORTED: "समर्थित",
  UNSUPPORTED: "अपर्याप्त साक्ष्य",
  CONTRADICTED: "विरोधाभासी",
  MANUAL_REVIEW: "मैनुअल समीक्षा आवश्यक",
};
const HINDI_SUMMARY_KEYS = [
  { key: "SUPPORTED", label: "समर्थित" },
  { key: "UNSUPPORTED", label: "अपर्याप्त साक्ष्य" },
  { key: "CONTRADICTED", label: "विरोधाभासी" },
  { key: "MANUAL_REVIEW", label: "मैनुअल समीक्षा आवश्यक" },
];

function EvidenceList({ evidence, lang = "en" }) {
  if (!evidence?.length) {
    return (
      <p className="muted">
        {lang === "hi"
          ? "कोई प्रासंगिक PubMed या WHO साक्ष्य नहीं मिला।"
          : "No relevant PubMed or WHO evidence found."}
      </p>
    );
  }
  return (
    <details>
      <summary>
        {lang === "hi"
          ? `${evidence.length} साक्ष्य उद्धरण (PubMed / WHO references)`
          : `${evidence.length} evidence passages`}
      </summary>
      <ul>
        {evidence.map((e, i) => {
          const isWho = e.source === "WHO";
          const sourceText = isWho
            ? `${e.pmid || "WHO"}: ${e.title || "WHO Guideline"}`
            : `PMID ${e.pmid}: ${e.title}${e.year ? ` (${e.year})` : ""}`;
          return (
            <li key={i}>
              “{e.sentence}”
              <br />
              <span className={`src-tag ${isWho ? "who" : "pubmed"}`}>
                {isWho ? "WHO" : "PubMed"}
              </span>{" "}
              {e.url ? (
                <a href={e.url} target="_blank" rel="noreferrer">
                  {sourceText}
                </a>
              ) : (
                <span className="muted">{sourceText}</span>
              )}
            </li>
          );
        })}
      </ul>
    </details>
  );
}

function Claim({ r }) {
  return (
    <article className={`claim ${r.label}`}>
      <header><span className="badge">{LABEL[r.label] || r.label}</span><span className="conf">{Math.round(r.confidence * 100)}% confidence · {r.method}</span></header>
      <p className="claim-text">{r.claim}</p>
      <EvidenceList evidence={r.evidence} />
    </article>
  );
}

function defaultHindiFlagExplanation(r) {
  if (r.flag_reason) return r.flag_reason;
  if (r.review_reason) return r.review_reason;
  if (r.label === "CONTRADICTED") {
    return "प्राप्त PubMed/WHO चिकित्सा साक्ष्य इस दावे के विपरीत हैं।";
  }
  if (r.label === "UNSUPPORTED") {
    return r.evidence?.length
      ? "उपलब्ध साक्ष्य इस दावे की पुष्टि करने के लिए अपर्याप्त हैं।"
      : "इस दावे के लिए कोई प्रासंगिक PubMed या WHO साक्ष्य नहीं मिला।";
  }
  if (r.label === "MANUAL_REVIEW") {
    return "अनुवाद की सटीकता सुनिश्चित करने के लिए मैनुअल समीक्षा आवश्यक है।";
  }
  return "प्राप्त PubMed/WHO चिकित्सा साक्ष्य इस दावे का समर्थन करते हैं।";
}

function HindiClaim({ r }) {
  const isFlagged = r.label !== "SUPPORTED";
  return (
    <article className={`claim ${r.label}`}>
      <header>
        <span className="badge">{HINDI_LABEL[r.label] || r.hindi_label || r.label}</span>
        <span className="conf">
          {r.manual_review_required
            ? `समीक्षा मोड (${r.method})`
            : `${Math.round((r.confidence || 0) * 100)}% विश्वास · ${r.method}`}
        </span>
      </header>
      <div className="hi-claim-pair">
        <div className="hi-claim-box">
          <span className="pair-label">मूल हिंदी दावा (Original Hindi)</span>
          <p className="claim-text">{r.original_claim_hi}</p>
        </div>
        <div className="hi-claim-box en">
          <span className="pair-label">अंग्रेज़ी अनुवाद (Translated English)</span>
          {r.translated_claim_en ? (
            <p className="claim-text en-text">{r.translated_claim_en}</p>
          ) : (
            <p className="bad small">अंग्रेज़ी अनुवाद उपलब्ध नहीं हो सका (Translation failed).</p>
          )}
        </div>
      </div>
      <p className={`${isFlagged ? "review-alert" : "flag-ok"} small`}>
        <strong>{isFlagged ? "चेतावनी / कारण (Flag reason):" : "सत्यापन नोट:"}</strong>{" "}
        {defaultHindiFlagExplanation(r)}
      </p>
      <EvidenceList evidence={r.evidence} lang="hi" />
    </article>
  );
}

export default function App() {
  const [page, setPage] = useState("verify");
  const [langMode, setLangMode] = useState("en");
  const [form, setForm] = useState({ question: "", answer: "" });
  const [hindiForm, setHindiForm] = useState({ question: "", answer: "", provider: "nvidia" });
  const [nvModels, setNvModels] = useState({ configured: false, list: [] });
  const [nvModel, setNvModel] = useState("");
  const [generating, setGenerating] = useState(false);
  const [data, setData] = useState(null);
  const [hindiData, setHindiData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // The first page generates answers with NVIDIA models only.
  useEffect(() => {
    fetch(`${API}/api/nvidia/models`)
      .then((r) => r.json())
      .then((j) => {
        const list = Array.from(new Set([...(j.suggested || []), ...(j.available || [])]));
        setNvModels({ configured: Boolean(j.configured), list });
        setNvModel((m) => m || list[0] || "");
      })
      .catch(() => setNvModels({ configured: false, list: [] }));
  }, []);

  async function generateWithNvidia() {
    if (!form.question.trim()) { setError("Type a health question first."); return; }
    setGenerating(true); setError(""); setData(null);
    try {
      const res = await fetch(`${API}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: form.question, provider: "nvidia", model: nvModel }),
      });
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || "NVIDIA request failed");
      setForm((f) => ({ ...f, answer: j.answer }));
    } catch (err) { setError(err.message); }
    setGenerating(false);
  }

  const nvPicker = (
    <select value={nvModel} onChange={(e) => setNvModel(e.target.value)} aria-label="NVIDIA model" disabled={!nvModels.configured}>
      {nvModels.list.map((m) => (
        <option key={m} value={m}>{modelLabel(m).name} ({modelLabel(m).vendor})</option>
      ))}
    </select>
  );

  async function run(e) {
    e.preventDefault();
    setLoading(true); setError(""); setData(null);
    try {
      const res = await fetch(`${API}/api/verify`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(form) });
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || "Request failed");
      setData(j);
    } catch (err) { setError(err.message); }
    setLoading(false);
  }

  async function runHindi(e) {
    e.preventDefault();
    setLoading(true); setError(""); setHindiData(null);
    try {
      const payload = {
        question: hindiForm.question,
        provider: "nvidia",
        ...(nvModel ? { model: nvModel } : {}),
        ...(hindiForm.answer.trim() ? { answer: hindiForm.answer } : {}),
      };
      const res = await fetch(`${API}/api/hindi/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const j = await res.json().catch(() => ({}));
      if (!res.ok) {
        const prefix = res.status === 503 ? "अनुवाद / सेवा त्रुटि (Translation or provider error): " : "";
        throw new Error(`${prefix}${j.error || `Request failed (HTTP ${res.status})`}`);
      }
      setHindiData(j);
    } catch (err) {
      setError(err.message || "Hindi verification request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className={`shell ${page === "compare" ? "wide" : page === "nvidia" ? "xwide" : ""}`}>
      <nav>
        <strong className="brand">MedVerify AI</strong>
        <button className={page === "verify" ? "on" : ""} onClick={() => setPage("verify")}>Verify an answer</button>
        <button className={page === "compare" ? "on" : ""} onClick={() => setPage("compare")}>Gemini Comparison</button>
        <button className={page === "nvidia" ? "on" : ""} onClick={() => setPage("nvidia")}>NVIDIA Models</button>
        <button className={page === "about" ? "on" : ""} onClick={() => setPage("about")}>How it works</button>
      </nav>
      <main>
        {page === "compare" ? (
          <LLMComparison apiBase={API} />
        ) : page === "nvidia" ? (
          <NvidiaArena apiBase={API} />
        ) : page === "about" ? (
          <section>
            <h1>How MedVerify checks an answer</h1>
            <p>Answers on the first page come from NVIDIA-hosted models (or paste your own). The answer is split into single claims. Each claim is searched on PubMed through NCBI E-utilities, and the best-matching abstract sentences are compared with the claim using a natural-language-inference model. Each claim is labelled supported, unsupported or contradicted, and a safer answer is rebuilt from the supported claims.</p>
            <p className="muted">MedVerify is a research aid. It does not give medical advice.</p>
          </section>
        ) : (<>
          <div className="verify-head">
            <h1>{langMode === "hi" ? "क्या यह हिंदी चिकित्सा उत्तर भरोसेमंद है?" : "Is this chatbot answer safe to trust?"}</h1>
            <div className="lang-controls">
              <label className="small muted" htmlFor="lang-select">Language</label>
              <select
                id="lang-select"
                aria-label="Language"
                value={langMode}
                onChange={(e) => { setLangMode(e.target.value); setError(""); }}
              >
                <option value="en">English</option>
                <option value="hi">Hindi (हिंदी)</option>
              </select>
            </div>
          </div>

          {langMode === "en" ? (
            <>
              <form onSubmit={run}>
                <label>Health question<input required value={form.question} onChange={(e) => setForm({ ...form, question: e.target.value })} /></label>
                <div className="gen-row">
                  <span className="small"><b>No answer yet?</b> Ask an NVIDIA model:</span>
                  {nvPicker}
                  <button type="button" className="ghost" onClick={generateWithNvidia} disabled={generating || !nvModels.configured}>
                    {generating ? "Generating…" : "Get answer from NVIDIA"}
                  </button>
                  {!nvModels.configured && <span className="muted small">Add NVIDIA_API_KEY to backend/.env to enable.</span>}
                </div>
                <label>Chatbot answer<textarea required rows={6} value={form.answer} onChange={(e) => setForm({ ...form, answer: e.target.value })} /></label>
                <div className="row">
                  <button className="primary" disabled={loading}>{loading ? "Checking claims…" : "Verify answer"}</button>
                  <button type="button" className="ghost" onClick={() => setForm(SAMPLE)}>Use an example</button>
                </div>
              </form>
              {error && <p role="alert" className="error">{error}</p>}
              {data && (<section aria-live="polite">
                <div className="summary">{Object.keys(LABEL).map((k) => <div key={k} className={`stat ${k}`}><b>{data.summary[k]}</b>{LABEL[k]}</div>)}</div>
                <h2>Claim by claim</h2>
                {data.results.map((r, i) => <Claim key={i} r={r} />)}
                <h2>Corrected answer</h2>
                <blockquote className="corrected">{data.corrected_answer}</blockquote>
              </section>)}
            </>
          ) : (
            <div className="hindi-scope" lang="hi">
              <div className="notice hi-banner">
                <p>
                  <strong>हिंदी सत्यापन (Hindi Verification):</strong> आपका हिंदी प्रश्न अंग्रेज़ी में अनुवादित कर PubMed और WHO साक्ष्यों से जांचा जाता है। हर हिंदी दावे को मूल रूप में रखकर उसके अंग्रेज़ी अनुवाद के साथ सत्यापित किया जाता है।
                </p>
                <button
                  type="button"
                  className="ghost"
                  onClick={() => { setLangMode("en"); setError(""); }}
                >
                  Switch to English
                </button>
              </div>
              <form onSubmit={runHindi}>
                <label>
                  हिंदी स्वास्थ्य प्रश्न (Hindi health question)
                  <input
                    required
                    placeholder="उदाहरण: टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है?"
                    value={hindiForm.question}
                    onChange={(e) => setHindiForm({ ...hindiForm, question: e.target.value })}
                  />
                </label>
                <label>
                  NVIDIA मॉडल (NVIDIA model, यदि नीचे उत्तर खाली छोड़ें)
                  {nvPicker}
                </label>
                <label>
                  हिंदी उत्तर (वैकल्पिक — खाली छोड़ने पर चयनित प्रदाता से हिंदी उत्तर बनाया जाएगा)
                  <textarea
                    rows={5}
                    placeholder="अपना हिंदी उत्तर यहाँ लिखें या LLM से उत्तर प्राप्त करने के लिए इसे खाली छोड़ें..."
                    value={hindiForm.answer}
                    onChange={(e) => setHindiForm({ ...hindiForm, answer: e.target.value })}
                  />
                </label>
                <div className="row">
                  <button className="primary" disabled={loading}>
                    {loading ? "जाँच जारी है… (Verifying)" : "हिंदी दावों की जाँच करें (Verify Hindi)"}
                  </button>
                  <button type="button" className="ghost" onClick={() => setHindiForm({ ...hindiForm, ...HINDI_SAMPLE })}>
                    हिंदी उदाहरण भरें (Use Hindi example)
                  </button>
                  <button
                    type="button"
                    className="ghost"
                    onClick={() => setHindiForm({ ...hindiForm, question: HINDI_SAMPLE.question, answer: "" })}
                  >
                    केवल प्रश्न उदाहरण (Question only)
                  </button>
                </div>
              </form>
              {loading && (
                <p className="notice" role="status">
                  हिंदी प्रश्न का अनुवाद, PubMed/WHO साक्ष्य खोज और दावों की जाँच चल रही है… कृपया प्रतीक्षा करें।
                </p>
              )}
              {error && <p role="alert" className="error">{error}</p>}
              {hindiData && (<section aria-live="polite">
                <div className="hi-meta">
                  <p><strong>मूल हिंदी प्रश्न (Original Hindi Question):</strong> {hindiData.original_question_hi}</p>
                  <p className="muted small"><strong>English search translation:</strong> {hindiData.translated_question_en}</p>
                  {hindiData.question_translation_warnings?.length > 0 && (
                    <p className="review-alert small">
                      <strong>Question translation check:</strong> {hindiData.question_translation_warnings.join("; ")}
                    </p>
                  )}
                  <p>
                    <strong>हिंदी उत्तर ({hindiData.generated ? `${hindiData.provider} · ${hindiData.model}` : "उपयोगकर्ता द्वारा दिया गया / Provided"}):</strong>{" "}
                    {hindiData.answer_hi}
                  </p>
                </div>
                <div className="summary four">
                  {HINDI_SUMMARY_KEYS.map(({ key, label }) => (
                    <div key={key} className={`stat ${key}`}>
                      <b>{hindiData.summary?.[key] ?? 0}</b>
                      {label}
                    </div>
                  ))}
                </div>
                <h2>दावा-दर-दावा सत्यापन (Claim-by-claim verification)</h2>
                {(hindiData.claims || []).map((r, i) => <HindiClaim key={i} r={r} />)}
              </section>)}
            </div>
          )}
        </>)}
      </main>
    </div>
  );
}
