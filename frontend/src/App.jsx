import { useEffect, useRef, useState } from "react";
import LLMComparison from "./components/LLMComparison.jsx";
import NvidiaArena, { modelLabel } from "./components/NvidiaArena.jsx";
import { blobToWav16kBase64 } from "./utils/audioWav.js";

const API = import.meta.env.VITE_API_URL || "http://localhost:5000";

const SAMPLE = {
  question: "How is type 2 diabetes treated?",
  answer:
    "Metformin is a first-line medication for type 2 diabetes. Insulin is never needed in type 2 diabetes. Drinking cinnamon tea cures diabetes within a week.",
};

const HINDI_SAMPLE = {
  question: "टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है?",
  answer:
    "टाइप 2 डायबिटीज के इलाज में मेटफॉर्मिन एक पहली पंक्ति की दवा है। दालचीनी की चाय पीने से 7 दिनों में डायबिटीज ठीक नहीं होती है।",
};

const FALLBACK_LANGUAGES = [
  { code: "en", name: "English", native_name: "English", bcp47: "en-IN" },
  { code: "hi", name: "Hindi", native_name: "हिन्दी", bcp47: "hi-IN" },
  { code: "mr", name: "Marathi", native_name: "मराठी", bcp47: "mr-IN" },
  { code: "kn", name: "Kannada", native_name: "ಕನ್ನಡ", bcp47: "kn-IN" },
  { code: "ta", name: "Tamil", native_name: "தமிழ்", bcp47: "ta-IN" },
  { code: "te", name: "Telugu", native_name: "తెలుగు", bcp47: "te-IN" },
  { code: "ml", name: "Malayalam", native_name: "മലയാളം", bcp47: "ml-IN" },
  { code: "bn", name: "Bengali", native_name: "বাংলা", bcp47: "bn-IN" },
  { code: "gu", name: "Gujarati", native_name: "ગુજરાતી", bcp47: "gu-IN" },
  { code: "pa", name: "Punjabi", native_name: "ਪੰਜਾਬੀ", bcp47: "pa-IN" },
  { code: "or", name: "Odia", native_name: "ଓଡ଼ିଆ", bcp47: "or-IN" },
  { code: "as", name: "Assamese", native_name: "অসমীয়া", bcp47: "as-IN" },
  { code: "ur", name: "Urdu", native_name: "اردو", bcp47: "ur-IN" },
];

const LABEL = { SUPPORTED: "Supported", UNSUPPORTED: "Unsupported", CONTRADICTED: "Contradicted" };

const STATUS_CLASS = {
  Supported: "SUPPORTED",
  "Partially supported": "UNSUPPORTED",
  Misleading: "CONTRADICTED",
  Unsupported: "UNSUPPORTED",
  "Insufficient evidence": "UNSUPPORTED",
};

function EvidenceList({ evidence }) {
  if (!evidence?.length) {
    return <p className="muted">No relevant PubMed or WHO evidence found.</p>;
  }
  return (
    <details>
      <summary>{evidence.length} evidence passages</summary>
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

function Claim({ r, isMultilingual }) {
  return (
    <article className={`claim ${r.label}`}>
      <header>
        <span className="badge">{LABEL[r.label] || r.label}</span>
        <span className="conf">
          {Math.round((r.confidence || 0) * 100)}% confidence · {r.method}
        </span>
      </header>
      {isMultilingual && r.original_claim && r.original_claim !== r.claim ? (
        <div className="hi-claim-pair">
          <div className="hi-claim-box">
            <span className="pair-label">Original Claim</span>
            <p className="claim-text indic-text">{r.original_claim}</p>
          </div>
          <div className="hi-claim-box en">
            <span className="pair-label">English Verification Claim</span>
            <p className="claim-text en-text">{r.claim}</p>
          </div>
        </div>
      ) : (
        <p className="claim-text">{r.claim}</p>
      )}
      {r.message && <p className="muted small">{r.message}</p>}
      <EvidenceList evidence={r.evidence} />
    </article>
  );
}

function CorrectedCard({ title, text, langCode, bcp47 }) {
  const [copied, setCopied] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [ttsNote, setTtsNote] = useState("");

  async function handleCopy() {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setTtsNote("Clipboard copy failed; please copy manually.");
    }
  }

  function handleSpeak() {
    if (!text) return;
    setTtsNote("");
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setTtsNote("Text-to-speech is not supported in this browser.");
      return;
    }
    const synth = window.speechSynthesis;
    if (speaking) {
      synth.cancel();
      setSpeaking(false);
      return;
    }
    synth.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = bcp47 || (langCode === "en" ? "en-IN" : `${langCode}-IN`);
    utter.rate = 0.95;
    utter.onend = () => setSpeaking(false);
    utter.onerror = () => {
      setSpeaking(false);
      setTtsNote("No offline voice pack installed for this language in your browser/OS.");
    };
    setSpeaking(true);
    synth.speak(utter);
  }

  return (
    <div className="corrected-card">
      <div className="corrected-head">
        <strong>{title}</strong>
        <div className="corrected-actions">
          <button type="button" className="ghost small-btn" onClick={handleSpeak}>
            {speaking ? "Stop audio" : "Listen"}
          </button>
          <button type="button" className="ghost small-btn" onClick={handleCopy}>
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      </div>
      <blockquote className="corrected indic-text">{text}</blockquote>
      {ttsNote && <p className="muted small">{ttsNote}</p>}
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState("verify");
  const [languages, setLanguages] = useState(FALLBACK_LANGUAGES);
  const [langChoice, setLangChoice] = useState("auto");
  const [form, setForm] = useState({ question: "", answer: "" });
  const [nvModels, setNvModels] = useState({ configured: false, list: [] });
  const [nvModel, setNvModel] = useState("");
  const [generating, setGenerating] = useState(false);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [recordingField, setRecordingField] = useState(null);
  const [transcribingField, setTranscribingField] = useState(null);
  const [error, setError] = useState("");

  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);

  useEffect(() => {
    fetch(`${API}/api/nvidia/models`)
      .then((r) => r.json())
      .then((j) => {
        const list = Array.from(new Set([...(j.suggested || []), ...(j.available || [])]));
        setNvModels({ configured: Boolean(j.configured), list });
        setNvModel((m) => m || list[0] || "");
      })
      .catch(() => setNvModels({ configured: false, list: [] }));

    fetch(`${API}/api/languages`)
      .then((r) => r.json())
      .then((j) => {
        if (Array.isArray(j.languages) && j.languages.length > 0) {
          setLanguages(j.languages);
        }
      })
      .catch(() => {});

    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  async function postJson(path, payload) {
    let res;
    try {
      res = await fetch(`${API}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {
      throw new Error(
        `Cannot reach MedVerify backend at ${API}${path}. Make sure Flask is running on ${API} and CORS is enabled.`
      );
    }
    const j = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(j.error || `Backend error (HTTP ${res.status})`);
    }
    return j;
  }

  async function generateWithNvidia() {
    if (!form.question.trim()) {
      setError("Type a health question first.");
      return;
    }
    setGenerating(true);
    setError("");
    setData(null);
    try {
      const j = await postJson("/api/generate", {
        question: form.question,
        provider: "nvidia",
        model: nvModel,
      });
      setForm((f) => ({ ...f, answer: j.answer }));
    } catch (err) {
      setError(err.message);
    } finally {
      setGenerating(false);
    }
  }

  async function toggleDictation(field) {
    setError("");
    if (recordingField === field) {
      recorderRef.current?.stop();
      setRecordingField(null);
      return;
    }
    if (recordingField) {
      setError("Stop the current recording before starting another.");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("Microphone recording is not supported in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (!blob.size) {
          setError("No audio was captured. Please speak clearly and retry.");
          return;
        }
        setTranscribingField(field);
        try {
          const audioBase64 = await blobToWav16kBase64(blob);
          const j = await postJson("/api/speech/transcribe", {
            audio_base64: audioBase64,
            language: langChoice,
          });
          setForm((prev) => ({ ...prev, [field]: j.transcript || "" }));
          if (langChoice === "auto" && j.detected_language?.code) {
            setLangChoice(j.detected_language.code);
          }
        } catch (err) {
          setError(err.message);
        } finally {
          setTranscribingField(null);
        }
      };

      recorder.start();
      setRecordingField(field);
    } catch (err) {
      if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
        setError("Microphone permission was denied. Allow microphone access in browser settings.");
      } else if (err?.name === "NotFoundError") {
        setError("No microphone device was found on this system.");
      } else {
        setError(err?.message || "Unable to access microphone.");
      }
    }
  }

  async function run(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    setData(null);
    try {
      const j = await postJson("/api/verify", {
        question: form.question,
        answer: form.answer,
        language: langChoice,
      });
      setData(j);
    } catch (err) {
      setError(err.message || "Verification request failed.");
    } finally {
      setLoading(false);
    }
  }

  const nvPicker = (
    <select
      value={nvModel}
      onChange={(e) => setNvModel(e.target.value)}
      aria-label="NVIDIA model"
      disabled={!nvModels.configured}
    >
      {nvModels.list.map((m) => (
        <option key={m} value={m}>
          {modelLabel(m).name} ({modelLabel(m).vendor})
        </option>
      ))}
    </select>
  );

  const detectedCode = data?.detected_language?.code || "en";
  const isMultilingual = detectedCode !== "en";
  const statusBadgeClass = STATUS_CLASS[data?.verification_status] || "UNSUPPORTED";

  return (
    <div className={`shell ${page === "compare" ? "wide" : page === "nvidia" ? "xwide" : ""}`}>
      <nav>
        <strong className="brand">MedVerify AI</strong>
        <button className={page === "verify" ? "on" : ""} onClick={() => setPage("verify")}>
          Verify an answer
        </button>
        <button className={page === "compare" ? "on" : ""} onClick={() => setPage("compare")}>
          Gemini Comparison
        </button>
        <button className={page === "nvidia" ? "on" : ""} onClick={() => setPage("nvidia")}>
          NVIDIA Models
        </button>
        <button className={page === "about" ? "on" : ""} onClick={() => setPage("about")}>
          How it works
        </button>
      </nav>
      <main>
        {page === "compare" ? (
          <LLMComparison apiBase={API} />
        ) : page === "nvidia" ? (
          <NvidiaArena apiBase={API} />
        ) : page === "about" ? (
          <section>
            <h1>How MedVerify checks an answer</h1>
            <p>
              MedVerify AI accepts questions and chatbot answers in English and Indian languages (Hindi, Marathi,
              Kannada, Tamil, Telugu, Malayalam, Bengali, Gujarati, Punjabi, Odia, Assamese, and Urdu) via text or
              offline Whisper voice dictation. Non-English inputs are translated locally offline (NLLB-200), verified
              claim-by-claim against PubMed and WHO guidelines using our fine-tuned DeBERTa NLI model, and returned
              with a simple, plain-language corrected answer in both English and your original language.
            </p>
            <p className="muted">MedVerify is a research aid. It does not give medical advice.</p>
          </section>
        ) : (
          <>
            <div className="verify-head">
              <h1>Is this chatbot answer safe to trust?</h1>
              <div className="lang-controls">
                <label className="small muted" htmlFor="lang-select">
                  Language
                </label>
                <select
                  id="lang-select"
                  aria-label="Language"
                  value={langChoice}
                  onChange={(e) => {
                    setLangChoice(e.target.value);
                    setError("");
                  }}
                >
                  <option value="auto">Auto-detect</option>
                  {languages.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.name} ({l.native_name})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <form onSubmit={run}>
              <div className="field-block">
                <div className="field-head">
                  <label htmlFor="q-input">Health question (any supported language)</label>
                  <button
                    type="button"
                    className={`ghost small-btn ${recordingField === "question" ? "recording" : ""}`}
                    onClick={() => toggleDictation("question")}
                    disabled={loading || transcribingField === "question"}
                  >
                    {transcribingField === "question"
                      ? "Transcribing…"
                      : recordingField === "question"
                      ? "Stop mic"
                      : "Speak question"}
                  </button>
                </div>
                <input
                  id="q-input"
                  className="indic-text"
                  required
                  placeholder="Enter or dictate your health question in English, Hindi, Marathi, Kannada, Tamil..."
                  value={form.question}
                  onChange={(e) => setForm({ ...form, question: e.target.value })}
                />
              </div>

              <div className="gen-row">
                <span className="small">
                  <b>No answer yet?</b> Ask an NVIDIA model:
                </span>
                {nvPicker}
                <button
                  type="button"
                  className="ghost"
                  onClick={generateWithNvidia}
                  disabled={generating || !nvModels.configured}
                >
                  {generating ? "Generating…" : "Get answer from NVIDIA"}
                </button>
                {!nvModels.configured && (
                  <span className="muted small">Add NVIDIA_API_KEY to backend/.env to enable.</span>
                )}
              </div>

              <div className="field-block">
                <div className="field-head">
                  <label htmlFor="ans-input">Chatbot answer (paste or dictate)</label>
                  <button
                    type="button"
                    className={`ghost small-btn ${recordingField === "answer" ? "recording" : ""}`}
                    onClick={() => toggleDictation("answer")}
                    disabled={loading || transcribingField === "answer"}
                  >
                    {transcribingField === "answer"
                      ? "Transcribing…"
                      : recordingField === "answer"
                      ? "Stop mic"
                      : "Speak answer"}
                  </button>
                </div>
                <textarea
                  id="ans-input"
                  className="indic-text"
                  required
                  rows={5}
                  placeholder="Paste the chatbot answer in your preferred language..."
                  value={form.answer}
                  onChange={(e) => setForm({ ...form, answer: e.target.value })}
                />
              </div>

              <div className="row">
                <button className="primary" disabled={loading || Boolean(recordingField)}>
                  {loading ? "Translating & verifying claims…" : "Verify answer"}
                </button>
                <button
                  type="button"
                  className="ghost"
                  onClick={() => {
                    setLangChoice("en");
                    setForm(SAMPLE);
                    setError("");
                  }}
                >
                  English example
                </button>
                <button
                  type="button"
                  className="ghost"
                  onClick={() => {
                    setLangChoice("auto");
                    setForm(HINDI_SAMPLE);
                    setError("");
                  }}
                >
                  Hindi example
                </button>
              </div>
            </form>

            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}

            {data && (
              <section aria-live="polite" className="results-section">
                <div className="status-banner">
                  <div>
                    <span className="muted small">Overall Verification Status</span>
                    <div>
                      <span className={`pill ${statusBadgeClass === "SUPPORTED" ? "ok" : statusBadgeClass === "CONTRADICTED" ? "bad" : "warn"}`}>
                        {data.verification_status || "Checked"}
                      </span>
                    </div>
                  </div>
                  <div className="muted small status-meta">
                    <span>
                      Detected language:{" "}
                      <b>
                        {data.detected_language?.name || "English"} (
                        {data.detected_language?.native_name || "English"})
                      </b>
                    </span>
                    {data.translation_backend && data.translation_backend !== "none (English input)" && (
                      <span> · Translator: {data.translation_backend}</span>
                    )}
                  </div>
                </div>

                <div className="summary">
                  {Object.keys(LABEL).map((k) => (
                    <div key={k} className={`stat ${k}`}>
                      <b>{data.summary?.[k] ?? 0}</b>
                      {LABEL[k]}
                    </div>
                  ))}
                </div>

                <h2>Corrected Answer (Simple Language)</h2>
                <div className={isMultilingual ? "corrected-grid" : ""}>
                  <CorrectedCard
                    title="Simple English"
                    text={data.corrected_answer_en || data.corrected_answer}
                    langCode="en"
                    bcp47="en-IN"
                  />
                  {isMultilingual && data.corrected_answer_original_lang && (
                    <CorrectedCard
                      title={`Original Language (${data.detected_language?.name || detectedCode})`}
                      text={data.corrected_answer_original_lang}
                      langCode={detectedCode}
                      bcp47={data.detected_language?.bcp47}
                    />
                  )}
                </div>

                <h2>Claim-by-Claim Analysis</h2>
                {(data.results || []).map((r, i) => (
                  <Claim key={i} r={r} isMultilingual={isMultilingual} />
                ))}
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}
