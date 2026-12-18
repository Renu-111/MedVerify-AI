import { useEffect, useMemo, useRef, useState } from "react";

async function blobToWav16kBase64(blob) {
  const arrayBuf = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is not supported in this browser.");
  }
  const ctx = new AudioCtx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
  } finally {
    await ctx.close().catch(() => {});
  }

  const targetRate = 16000;
  const targetLen = Math.max(1, Math.ceil(decoded.duration * targetRate));
  const offline = new OfflineAudioContext(1, targetLen, targetRate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  const samples = rendered.getChannelData(0);

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export default function Translator({ apiBase }) {
  const [meta, setMeta] = useState(null);
  const [sourceLang, setSourceLang] = useState("hi");
  const [targetLang, setTargetLang] = useState("en");
  const [inputText, setInputText] = useState("");
  const [outputText, setOutputText] = useState("");
  const [gender, setGender] = useState("female");
  const [audioUrl, setAudioUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [ttsLoading, setTtsLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const [statusNote, setStatusNote] = useState("");

  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);
  const audioRef = useRef(null);

  async function apiRequest(path, options = {}) {
    let res;
    try {
      res = await fetch(`${apiBase}${path}`, options);
    } catch {
      throw new Error(`Cannot reach MedVerify backend at ${apiBase}${path}. Ensure the Flask server is running.`);
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(body.error || `BHASHINI request failed (HTTP ${res.status}).`);
    }
    return body;
  }

  useEffect(() => {
    let active = true;
    apiRequest("/api/translator/languages")
      .then((data) => {
        if (!active) return;
        setMeta(data);
        const langs = data.languages || [];
        const pairs = data.translation_pairs || [];
        if (pairs.length > 0) {
          const hasDefault = pairs.some((p) => p.source === "hi" && p.target === "en");
          if (!hasDefault) {
            setSourceLang(pairs[0].source);
            setTargetLang(pairs[0].target);
          }
        } else if (langs.length >= 2) {
          if (!langs.some((l) => l.code === "hi")) setSourceLang(langs[0].code);
          if (!langs.some((l) => l.code === "en")) setTargetLang(langs[1].code);
        }
      })
      .catch((err) => {
        if (active) setError(err.message);
      });
    return () => {
      active = false;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, [apiBase]);

  const languages = meta?.languages || [];
  const pairs = meta?.translation_pairs || [];

  const availableTargets = useMemo(() => {
    if (!meta?.verified_via_api || pairs.length === 0) {
      return languages.filter((l) => l.code !== sourceLang);
    }
    const allowed = new Set(pairs.filter((p) => p.source === sourceLang).map((p) => p.target));
    return languages.filter((l) => allowed.has(l.code));
  }, [languages, pairs, sourceLang, meta?.verified_via_api]);

  useEffect(() => {
    if (availableTargets.length > 0 && !availableTargets.some((l) => l.code === targetLang)) {
      setTargetLang(availableTargets[0].code);
    }
  }, [availableTargets, targetLang]);

  const canSwap = useMemo(() => {
    if (sourceLang === targetLang) return false;
    if (!meta?.verified_via_api || pairs.length === 0) return true;
    return pairs.some((p) => p.source === targetLang && p.target === sourceLang);
  }, [sourceLang, targetLang, pairs, meta?.verified_via_api]);

  function handleSwap() {
    if (!canSwap) return;
    setSourceLang(targetLang);
    setTargetLang(sourceLang);
    if (outputText) {
      setInputText(outputText);
      setOutputText(inputText);
    }
    setAudioUrl("");
    setError("");
  }

  function handleClear() {
    setInputText("");
    setOutputText("");
    setAudioUrl("");
    setError("");
    setStatusNote("");
    setCopied(false);
  }

  async function handleTranslate(e) {
    e?.preventDefault();
    if (!inputText.trim()) return;
    setLoading(true);
    setError("");
    setStatusNote("");
    setAudioUrl("");
    try {
      const res = await apiRequest("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: inputText,
          source_lang: sourceLang,
          target_lang: targetLang,
        }),
      });
      setOutputText(res.translated_text || "");
      setStatusNote(`Translated via BHASHINI (${res.service_id || "NMT"})`);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleCopy() {
    if (!outputText) return;
    try {
      await navigator.clipboard.writeText(outputText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setError("Clipboard copy failed. Please copy the translated text manually.");
    }
  }

  async function toggleRecording() {
    setError("");
    setStatusNote("");
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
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
          setError("No audio was captured. Please try speaking again.");
          return;
        }
        setLoading(true);
        setAudioUrl("");
        try {
          const audioBase64 = await blobToWav16kBase64(blob);
          const res = await apiRequest("/api/translator/speech-translate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              audio_base64: audioBase64,
              source_lang: sourceLang,
              target_lang: targetLang,
              audio_format: "wav",
              sampling_rate: 16000,
            }),
          });
          setInputText(res.transcript || "");
          setOutputText(res.translated_text || "");
          setStatusNote("Recognized & translated via BHASHINI ASR + NMT");
        } catch (err) {
          setError(err.message);
        } finally {
          setLoading(false);
        }
      };

      recorder.start();
      setRecording(true);
      setStatusNote("Listening… click the microphone button again to stop and translate.");
    } catch (err) {
      if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
        setError("Microphone permission was denied. Allow microphone access in browser settings and retry.");
      } else if (err?.name === "NotFoundError") {
        setError("No microphone device was found on this system.");
      } else {
        setError(err?.message || "Unable to access microphone.");
      }
    }
  }

  async function handleSpeak() {
    if (!outputText.trim()) return;
    setTtsLoading(true);
    setError("");
    try {
      const res = await apiRequest("/api/translator/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: outputText,
          language: targetLang,
          gender,
          sampling_rate: 16000,
        }),
      });
      const src = `data:audio/${res.audio_format || "wav"};base64,${res.audio_base64}`;
      setAudioUrl(src);
      setTimeout(() => {
        audioRef.current?.play().catch(() => {});
      }, 60);
    } catch (err) {
      setError(err.message);
    } finally {
      setTtsLoading(false);
    }
  }

  return (
    <section className="tr-wrap">
      <div className="tr-head">
        <div>
          <h1>BHASHINI Multilingual Medical Translator</h1>
          <p className="muted small">
            Translate medical text and speech across English and Indian languages via Digital India BHASHINI (ASR, NMT &amp; TTS).
          </p>
        </div>
        {meta && (
          <span className={`pill ${meta.configured ? "ok" : "warn"}`}>
            {meta.configured ? "BHASHINI Connected" : "BHASHINI Credentials Missing"}
          </span>
        )}
      </div>

      {meta && !meta.configured && (
        <p className="notice">
          <strong>Configuration required:</strong> {meta.status_message} Set{" "}
          <code>BHASHINI_USER_ID</code> and <code>BHASHINI_API_KEY</code> in <code>backend/.env</code> and restart Flask.
        </p>
      )}

      <form onSubmit={handleTranslate} className="tr-card">
        <div className="tr-lang-bar">
          <label className="tr-lang-field">
            Source language
            <select value={sourceLang} onChange={(e) => setSourceLang(e.target.value)} aria-label="Source language">
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.name} ({l.native_name})
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            className="ghost tr-swap"
            onClick={handleSwap}
            disabled={!canSwap || loading || recording}
            title="Swap source and target languages"
            aria-label="Swap languages"
          >
            ⇄
          </button>

          <label className="tr-lang-field">
            Target language
            <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)} aria-label="Target language">
              {availableTargets.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.name} ({l.native_name})
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="tr-grid">
          <div className="tr-pane">
            <div className="tr-pane-head">
              <strong>Input ({sourceLang.toUpperCase()})</strong>
              <div className="tr-pane-actions">
                <button
                  type="button"
                  className={`ghost tr-icon-btn ${recording ? "recording" : ""}`}
                  onClick={toggleRecording}
                  disabled={loading}
                  aria-label={recording ? "Stop recording" : "Record speech"}
                  title={recording ? "Stop recording & translate" : "Speak in source language"}
                >
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
                    <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                    <line x1="12" y1="19" x2="12" y2="23" />
                    <line x1="8" y1="23" x2="16" y2="23" />
                  </svg>
                  {recording ? "Stop" : "Speak"}
                </button>
                <button type="button" className="ghost tr-icon-btn" onClick={handleClear} disabled={loading || recording}>
                  Clear
                </button>
              </div>
            </div>
            <textarea
              rows={6}
              className="tr-textarea hindi-scope"
              placeholder="Enter medical text or click Speak to dictate..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
            />
          </div>

          <div className="tr-pane">
            <div className="tr-pane-head">
              <strong>Translation ({targetLang.toUpperCase()})</strong>
              <div className="tr-pane-actions">
                <select
                  aria-label="TTS voice gender"
                  className="tr-gender"
                  value={gender}
                  onChange={(e) => setGender(e.target.value)}
                  disabled={ttsLoading}
                >
                  <option value="female">Female voice</option>
                  <option value="male">Male voice</option>
                </select>
                <button
                  type="button"
                  className="ghost tr-icon-btn"
                  onClick={handleSpeak}
                  disabled={!outputText.trim() || ttsLoading}
                  aria-label="Listen to translated speech"
                >
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                    <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                    <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                    <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                  </svg>
                  {ttsLoading ? "Generating…" : "Listen"}
                </button>
                <button
                  type="button"
                  className="ghost tr-icon-btn"
                  onClick={handleCopy}
                  disabled={!outputText}
                >
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
            </div>
            <textarea
              rows={6}
              readOnly
              className="tr-textarea hindi-scope"
              placeholder="Translated output will appear here..."
              value={outputText}
            />
          </div>
        </div>

        <div className="row tr-submit-row">
          <button className="primary" disabled={loading || recording || !inputText.trim()}>
            {loading ? "Translating via BHASHINI…" : "Translate"}
          </button>
          {(loading || ttsLoading) && <span className="tr-spinner" aria-hidden="true" />}
          {statusNote && <span className="muted small">{statusNote}</span>}
        </div>
      </form>

      {error && <p role="alert" className="error">{error}</p>}

      {audioUrl && (
        <div className="tr-audio-box">
          <strong className="small">Translated Speech Audio ({targetLang.toUpperCase()} · {gender}):</strong>
          <audio ref={audioRef} controls src={audioUrl} className="tr-audio-player" />
        </div>
      )}
    </section>
  );
}
