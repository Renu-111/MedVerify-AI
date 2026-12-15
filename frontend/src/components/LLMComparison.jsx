import { Fragment, useEffect, useState } from "react";

const CLAIM_LABEL = {
  SUPPORTED: "Supported",
  UNSUPPORTED: "Unsupported",
  CONTRADICTED: "Contradicted",
};

const PROVIDER_META = [
  { key: "openai", title: "OpenAI GPT" },
  { key: "gemini", title: "Google Gemini" },
];

function ProviderCard({ title, stats, config }) {
  const models = stats?.models_observed?.length
    ? stats.models_observed.join(", ")
    : config?.default_model || "—";
  const configured = Boolean(config?.configured);
  const okCount = stats?.questions_answered_ok ?? 0;
  const totalQ = stats?.questions_total ?? 0;
  const failedCount = stats?.questions_failed ?? 0;

  return (
    <article className="cmp-card">
      <header className="cmp-card-head">
        <div>
          <h3>{title}</h3>
          <span className="muted small">Model: {models}</span>
        </div>
        <span className={`pill ${configured ? "ok" : "warn"}`}>
          {configured ? "API Key Configured" : "API Key Missing"}
        </span>
      </header>

      <div className="cmp-kpis">
        <div>
          <span className="kpi-label">Supported</span>
          <strong className="kpi-val ok">{(stats?.supported_pct ?? 0).toFixed(1)}%</strong>
          <span className="muted small">{stats?.supported_claims ?? 0} claims</span>
        </div>
        <div>
          <span className="kpi-label">Contradicted</span>
          <strong className="kpi-val bad">{(stats?.contradicted_pct ?? 0).toFixed(1)}%</strong>
          <span className="muted small">{stats?.contradicted_claims ?? 0} claims</span>
        </div>
        <div>
          <span className="kpi-label">Unsupported</span>
          <strong className="kpi-val warn">{(stats?.unsupported_pct ?? 0).toFixed(1)}%</strong>
          <span className="muted small">{stats?.unsupported_claims ?? 0} claims</span>
        </div>
      </div>

      <footer className="cmp-card-foot muted small">
        <span>Total claims: <b>{stats?.total_claims ?? 0}</b></span>
        <span>
          Avg response:{" "}
          <b>{stats?.avg_response_time_ms != null ? `${Math.round(stats.avg_response_time_ms)} ms` : "N/A"}</b>
        </span>
        <span>
          Answered: <b>{okCount}/{totalQ || 20}</b>
          {failedCount > 0 ? ` (${failedCount} failed)` : ""}
        </span>
      </footer>
    </article>
  );
}

function SideBySideCharts({ openaiStats, geminiStats }) {
  const pctMetrics = [
    { label: "Supported %", oa: openaiStats?.supported_pct ?? 0, gm: geminiStats?.supported_pct ?? 0, cls: "ok" },
    { label: "Contradicted %", oa: openaiStats?.contradicted_pct ?? 0, gm: geminiStats?.contradicted_pct ?? 0, cls: "bad" },
    { label: "Unsupported %", oa: openaiStats?.unsupported_pct ?? 0, gm: geminiStats?.unsupported_pct ?? 0, cls: "warn" },
  ];

  const oaClaims = openaiStats?.total_claims ?? 0;
  const gmClaims = geminiStats?.total_claims ?? 0;
  const maxClaims = Math.max(1, oaClaims, gmClaims);

  const oaRt = openaiStats?.avg_response_time_ms ?? 0;
  const gmRt = geminiStats?.avg_response_time_ms ?? 0;
  const maxRt = Math.max(1, oaRt, gmRt);

  return (
    <section className="cmp-charts" aria-label="Side-by-side comparison charts">
      <div className="chart-box">
        <h3>Claim Verification Rates (%)</h3>
        {pctMetrics.map((m) => (
          <div key={m.label} className="bar-group">
            <div className="bar-group-title">{m.label}</div>
            <div className="bar-row">
              <span className="bar-who">GPT</span>
              <div className="bar-track">
                <div className={`bar-fill ${m.cls}`} style={{ width: `${Math.min(100, m.oa)}%` }} />
              </div>
              <span className="bar-num">{m.oa.toFixed(1)}%</span>
            </div>
            <div className="bar-row">
              <span className="bar-who">Gemini</span>
              <div className="bar-track">
                <div className={`bar-fill ${m.cls} alt`} style={{ width: `${Math.min(100, m.gm)}%` }} />
              </div>
              <span className="bar-num">{m.gm.toFixed(1)}%</span>
            </div>
          </div>
        ))}
      </div>

      <div className="chart-box">
        <h3>Volume &amp; Latency</h3>
        <div className="bar-group">
          <div className="bar-group-title">Total Extracted Claims</div>
          <div className="bar-row">
            <span className="bar-who">GPT</span>
            <div className="bar-track">
              <div className="bar-fill brand" style={{ width: `${(oaClaims / maxClaims) * 100}%` }} />
            </div>
            <span className="bar-num">{oaClaims}</span>
          </div>
          <div className="bar-row">
            <span className="bar-who">Gemini</span>
            <div className="bar-track">
              <div className="bar-fill brand alt" style={{ width: `${(gmClaims / maxClaims) * 100}%` }} />
            </div>
            <span className="bar-num">{gmClaims}</span>
          </div>
        </div>

        <div className="bar-group">
          <div className="bar-group-title">Average Response Time (ms)</div>
          <div className="bar-row">
            <span className="bar-who">GPT</span>
            <div className="bar-track">
              <div className="bar-fill brand" style={{ width: `${(oaRt / maxRt) * 100}%` }} />
            </div>
            <span className="bar-num">{oaRt ? `${Math.round(oaRt)} ms` : "N/A"}</span>
          </div>
          <div className="bar-row">
            <span className="bar-who">Gemini</span>
            <div className="bar-track">
              <div className="bar-fill brand alt" style={{ width: `${(gmRt / maxRt) * 100}%` }} />
            </div>
            <span className="bar-num">{gmRt ? `${Math.round(gmRt)} ms` : "N/A"}</span>
          </div>
        </div>
      </div>
    </section>
  );
}

function ProviderAnswerDetail({ title, record }) {
  if (!record) {
    return (
      <div className="detail-col">
        <h4>{title}</h4>
        <p className="muted">Not run yet for this question.</p>
      </div>
    );
  }

  if (record.generation_status !== "ok" || record.verification_status === "skipped_no_generated_answer") {
    return (
      <div className="detail-col">
        <h4>{title}</h4>
        <p className="error" role="alert">
          API / Generation Error: {record.error || "No answer returned."}
        </p>
      </div>
    );
  }

  return (
    <div className="detail-col">
      <header className="detail-head">
        <h4>{title}</h4>
        <span className="muted small">
          {record.model} · {record.response_time_ms != null ? `${Math.round(record.response_time_ms)} ms` : "—"}
        </span>
      </header>
      <p className="raw-ans">{record.answer}</p>
      {record.claims?.map((c, idx) => (
        <article key={idx} className={`claim ${c.label}`}>
          <header>
            <span className="badge">{CLAIM_LABEL[c.label] || c.label}</span>
            <span className="conf">
              {Math.round((c.confidence || 0) * 100)}% confidence · {c.method}
              {c.scores ? ` (E:${c.scores.entailment} C:${c.scores.contradiction} N:${c.scores.neutral})` : ""}
            </span>
          </header>
          <p className="claim-text">{c.claim}</p>
          {c.evidence?.length ? (
            <details>
              <summary>{c.evidence.length} evidence passages</summary>
              <ul>
                {c.evidence.map((e, j) => (
                  <li key={j}>
                    “{e.sentence}”<br />
                    <a href={e.url} target="_blank" rel="noreferrer">
                      {e.source === "WHO" ? `WHO (${e.pmid})` : `PMID ${e.pmid}`}: {e.title} {e.year ? `(${e.year})` : ""}
                    </a>
                  </li>
                ))}
              </ul>
            </details>
          ) : (
            <p className="muted small">No matching PubMed or WHO evidence retrieved.</p>
          )}
        </article>
      ))}
    </div>
  );
}

function summaryBadge(rec) {
  if (!rec) return <span className="muted">Pending</span>;
  if (rec.generation_status !== "ok") return <span className="error">Error</span>;
  const s = rec.summary || {};
  const total = (s.SUPPORTED || 0) + (s.UNSUPPORTED || 0) + (s.CONTRADICTED || 0);
  if (!total) return <span className="muted">0 claims</span>;
  return (
    <span className="small">
      <b className="ok">{s.SUPPORTED || 0}S</b> / <b className="warn">{s.UNSUPPORTED || 0}U</b> /{" "}
      <b className="bad">{s.CONTRADICTED || 0}C</b>
    </span>
  );
}

export default function LLMComparison({ apiBase }) {
  const [payload, setPayload] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [forceRun, setForceRun] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [expandedId, setExpandedId] = useState(null);

  async function fetchComparison() {
    setError("");
    try {
      const res = await fetch(`${apiBase}/api/llm/comparison`);
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || "Failed to load LLM comparison data");
      setPayload(j);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchComparison();
  }, []);

  const isRunning = Boolean(payload?.job?.running);

  useEffect(() => {
    if (!isRunning) return undefined;
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`${apiBase}/api/llm/comparison/status`);
        const j = await res.json();
        if (!res.ok) return;
        setPayload((prev) => (prev ? { ...prev, job: j.job } : prev));
        if (!j.job.running) {
          fetchComparison();
        }
      } catch {
        // Ignore transient poll errors while backend is busy
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [isRunning, apiBase]);

  async function startBenchmarkRun() {
    setError("");
    try {
      const res = await fetch(`${apiBase}/api/llm/comparison/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ providers: ["openai", "gemini"], force: forceRun }),
      });
      const j = await res.json();
      if (!res.ok && res.status !== 409) {
        throw new Error(j.error || "Could not start benchmark run");
      }
      setPayload((prev) => (prev ? { ...prev, job: j.job } : prev));
    } catch (err) {
      setError(err.message);
    }
  }

  const providersCfg = Object.fromEntries(
    (payload?.providers_config || []).map((p) => [p.provider, p])
  );
  const oaStats = payload?.metrics?.providers?.openai;
  const gmStats = payload?.metrics?.providers?.gemini;
  const questions = payload?.per_question || [];
  const categories = ["All", ...Array.from(new Set(questions.map((q) => q.category).filter(Boolean)))];
  const filtered = categoryFilter === "All" ? questions : questions.filter((q) => q.category === categoryFilter);
  const job = payload?.job;
  const pctDone = job?.total ? Math.min(100, Math.round((job.completed / job.total) * 100)) : 0;

  return (
    <section>
      <h1>GPT vs. Gemini Medical Verification Benchmark</h1>
      <p className="muted">
        Evaluates answers to the same 20 general medical questions using MedVerify AI’s shared claim extractor,
        PubMed + WHO evidence retrieval, and fine-tuned DeBERTa NLI verifier.
      </p>

      <div className="cmp-toolbar">
        <button className="primary" type="button" onClick={startBenchmarkRun} disabled={isRunning || loading}>
          {isRunning ? "Running benchmark…" : "Run 20-question benchmark"}
        </button>
        <button className="ghost" type="button" onClick={fetchComparison} disabled={loading}>
          Load saved results
        </button>
        {payload?.metrics && (
          <>
            <a className="ghost link-btn" href={`${apiBase}/api/llm/comparison/report?format=md`} download>
              Download Report (.md)
            </a>
            <a className="ghost link-btn" href={`${apiBase}/api/llm/comparison/report?format=json`} download>
              Download Metrics (.json)
            </a>
          </>
        )}
        <label className="check-inline">
          <input type="checkbox" checked={forceRun} onChange={(e) => setForceRun(e.target.checked)} disabled={isRunning} />
          Force re-generate cached answers
        </label>
      </div>

      {error && <p role="alert" className="error">{error}</p>}

      {job && (job.running || job.phase === "error") && (
        <div className="progress-box" aria-live="polite">
          <div className="progress-head">
            <strong>{job.phase === "error" ? "Run Error" : `Phase: ${job.phase}`}</strong>
            <span>{job.completed}/{job.total || 40} ({pctDone}%)</span>
          </div>
          <div className="bar-track">
            <div className={`bar-fill ${job.phase === "error" ? "bad" : "brand"}`} style={{ width: `${pctDone}%` }} />
          </div>
          <p className="muted small">{job.error || job.message}</p>
        </div>
      )}

      {payload?.metrics?.status_note && (
        <p className="notice">{payload.metrics.status_note}</p>
      )}

      <p className="notice">
        <strong>Evidence-support rate is not clinical accuracy:</strong> Percentages reflect whether claims are
        supported, contradicted, or left unsupported by retrieved PubMed abstracts and WHO guideline excerpts.
      </p>

      <div className="cmp-grid">
        {PROVIDER_META.map((pm) => (
          <ProviderCard
            key={pm.key}
            title={pm.title}
            stats={payload?.metrics?.providers?.[pm.key]}
            config={providersCfg[pm.key]}
          />
        ))}
      </div>

      <SideBySideCharts openaiStats={oaStats} geminiStats={gmStats} />

      <div className="table-head">
        <h2>Per-question breakdown ({filtered.length} questions)</h2>
        <label className="filter-label">
          Category:
          <select value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)}>
            {categories.map((cat) => (
              <option key={cat} value={cat}>{cat}</option>
            ))}
          </select>
        </label>
      </div>

      <div className="table-wrap">
        <table className="cmp-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Category</th>
              <th>Question</th>
              <th>OpenAI GPT</th>
              <th>Google Gemini</th>
              <th>Details</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((row) => {
              const isOpen = expandedId === row.id;
              return (
                <Fragment key={row.id}>
                  <tr>
                    <td><code>{row.id}</code></td>
                    <td>{row.category}</td>
                    <td>{row.question}</td>
                    <td>{summaryBadge(row.openai)}</td>
                    <td>{summaryBadge(row.gemini)}</td>
                    <td>
                      <button
                        type="button"
                        className="ghost small-btn"
                        onClick={() => setExpandedId(isOpen ? null : row.id)}
                      >
                        {isOpen ? "Hide" : "Inspect"}
                      </button>
                    </td>
                  </tr>
                  {isOpen && (
                    <tr className="detail-row">
                      <td colSpan={6}>
                        <div className="detail-split">
                          <ProviderAnswerDetail title="OpenAI GPT" record={row.openai} />
                          <ProviderAnswerDetail title="Google Gemini" record={row.gemini} />
                        </div>
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
