import { Fragment, useEffect, useState } from "react";

const CLAIM_LABEL = {
  SUPPORTED: "Supported",
  UNSUPPORTED: "Unsupported",
  CONTRADICTED: "Contradicted",
};

// Plain-language role of each model alias in the comparison.
const MODEL_ROLE = {
  "gemini-flash-latest": "Newest full model",
  "gemini-3-flash-preview": "Previous generation",
  "gemini-flash-lite-latest": "Small, fast & cheap",
};

// "gemini-3.8-flash" -> "Gemini 3.8 Flash"
function prettyName(version) {
  return String(version || "")
    .split(",")[0]
    .trim()
    .split("-")
    .map((w) => (w === "gemini" ? "Gemini" : w.charAt(0).toUpperCase() + w.slice(1)))
    .join(" ");
}

function shortName(version) {
  return prettyName(version).replace(/^Gemini /, "");
}

function ModelCard({ model, stats, best }) {
  const okCount = stats?.questions_answered_ok ?? 0;
  const totalQ = stats?.questions_total ?? 20;
  return (
    <article className={`cmp-card ${best ? "best" : ""}`}>
      <header className="cmp-card-head">
        <div>
          <h3>{prettyName(model.model_version)}</h3>
          <span className="muted small">
            {MODEL_ROLE[model.key] || "Gemini model"} · <code>{model.key}</code>
          </span>
        </div>
        {best && <span className="pill ok">Best evidence support</span>}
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
          <b>{stats?.avg_response_time_ms != null ? `${(stats.avg_response_time_ms / 1000).toFixed(1)} s` : "N/A"}</b>
        </span>
        <span>Answered: <b>{okCount}/{totalQ}</b></span>
      </footer>
    </article>
  );
}

function Bars({ title, models, statsOf, value, format, cls, max }) {
  const vals = models.map((m) => value(statsOf(m.key)) || 0);
  const top = max ?? Math.max(1, ...vals);
  return (
    <div className="bar-group">
      <div className="bar-group-title">{title}</div>
      {models.map((m, i) => (
        <div key={m.key} className="bar-row">
          <span className="bar-who" title={prettyName(m.model_version)}>{shortName(m.model_version)}</span>
          <div className="bar-track">
            <div className={`bar-fill ${cls} m${i}`} style={{ width: `${Math.min(100, (vals[i] / top) * 100)}%` }} />
          </div>
          <span className="bar-num">{format(vals[i])}</span>
        </div>
      ))}
    </div>
  );
}

function ComparisonCharts({ models, statsOf }) {
  const pct = (v) => `${v.toFixed(1)}%`;
  return (
    <section className="cmp-charts" aria-label="Side-by-side comparison charts">
      <div className="chart-box">
        <h3>Claim verification rates</h3>
        <Bars title="Supported %" models={models} statsOf={statsOf} value={(s) => s?.supported_pct} format={pct} cls="ok" max={100} />
        <Bars title="Contradicted %" models={models} statsOf={statsOf} value={(s) => s?.contradicted_pct} format={pct} cls="bad" max={100} />
        <Bars title="Unsupported %" models={models} statsOf={statsOf} value={(s) => s?.unsupported_pct} format={pct} cls="warn" max={100} />
      </div>
      <div className="chart-box">
        <h3>Volume &amp; speed</h3>
        <Bars title="Claims extracted (20 answers)" models={models} statsOf={statsOf} value={(s) => s?.total_claims} format={(v) => String(v)} cls="brand" />
        <Bars title="Average response time" models={models} statsOf={statsOf} value={(s) => s?.avg_response_time_ms} format={(v) => (v ? `${(v / 1000).toFixed(1)} s` : "N/A")} cls="brand" />
      </div>
    </section>
  );
}

function AnswerDetail({ title, record }) {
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
        <p className="error" role="alert">Generation error: {record.error || "No answer returned."}</p>
      </div>
    );
  }
  return (
    <div className="detail-col">
      <header className="detail-head">
        <h4>{title}</h4>
        <span className="muted small">
          {record.response_time_ms != null ? `${(record.response_time_ms / 1000).toFixed(1)} s` : "—"}
        </span>
      </header>
      {record.claims?.map((c, idx) => (
        <article key={idx} className={`claim ${c.label}`}>
          <header>
            <span className="badge">{CLAIM_LABEL[c.label] || c.label}</span>
            <span className="conf">{Math.round((c.confidence || 0) * 100)}% confidence</span>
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
    <span className="small" title="Supported / Unsupported / Contradicted">
      <b className="ok">{s.SUPPORTED || 0}✓</b> / <b className="warn">{s.UNSUPPORTED || 0}?</b> /{" "}
      <b className="bad">{s.CONTRADICTED || 0}✗</b>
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
      const res = await fetch(`${apiBase}/api/llm/gemini-models`);
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || "Failed to load model comparison data");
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
        if (!j.job.running) fetchComparison();
      } catch {
        // Ignore transient poll errors while backend is busy
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [isRunning, apiBase]);

  async function startRun() {
    setError("");
    try {
      const res = await fetch(`${apiBase}/api/llm/gemini-models/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ models: (payload?.models || []).map((m) => m.key), force: forceRun }),
      });
      const j = await res.json();
      if (!res.ok && res.status !== 409) throw new Error(j.error || "Could not start the comparison run");
      setPayload((prev) => (prev ? { ...prev, job: { ...j.job, running: true } } : prev));
    } catch (err) {
      setError(err.message);
    }
  }

  const models = payload?.models || [];
  const statsOf = (key) => payload?.metrics?.providers?.[key];
  const hasResults = Boolean(payload?.has_saved_results);
  // "Best" = highest supported %, ties broken by fewer contradictions.
  const bestKey = hasResults
    ? [...models].sort(
        (a, b) =>
          (statsOf(b.key)?.supported_pct ?? 0) - (statsOf(a.key)?.supported_pct ?? 0) ||
          (statsOf(a.key)?.contradicted_pct ?? 0) - (statsOf(b.key)?.contradicted_pct ?? 0)
      )[0]?.key
    : null;
  const questions = payload?.per_question || [];
  const categories = ["All", ...Array.from(new Set(questions.map((q) => q.category).filter(Boolean)))];
  const filtered = categoryFilter === "All" ? questions : questions.filter((q) => q.category === categoryFilter);
  const job = payload?.job;
  const pctDone = job?.total ? Math.min(100, Math.round((job.completed / job.total) * 100)) : 0;
  const cols = { gridTemplateColumns: `repeat(${Math.max(1, models.length)}, minmax(0, 1fr))` };

  return (
    <section>
      <h1>Gemini Model Comparison</h1>
      <p className="muted">
        {models.length || 3} Google Gemini models answer the same 20 medical questions. Every answer is split into
        claims and checked by MedVerify AI against live PubMed research and WHO guidelines, using the same pipeline
        for every model.
      </p>
      {models.length > 0 && (
        <p className="model-chips">
          Models compared:{" "}
          {models.map((m) => (
            <span key={m.key} className="chip">{prettyName(m.model_version)}</span>
          ))}
        </p>
      )}

      <div className="cmp-toolbar">
        {payload?.gemini_configured && (
          <button className="primary" type="button" onClick={startRun} disabled={isRunning || loading}>
            {isRunning ? "Running comparison…" : hasResults ? "Re-run comparison (20 questions)" : "Run comparison (20 questions)"}
          </button>
        )}
        <button className="ghost" type="button" onClick={fetchComparison} disabled={loading}>
          Reload results
        </button>
        {payload?.metrics && (
          <>
            <a className="ghost link-btn" href={`${apiBase}/api/llm/gemini-models/report?format=md`} download>
              Download report (.md)
            </a>
            <a className="ghost link-btn" href={`${apiBase}/api/llm/gemini-models/report?format=json`} download>
              Download metrics (.json)
            </a>
          </>
        )}
        {payload?.gemini_configured && (
          <label className="check-inline">
            <input type="checkbox" checked={forceRun} onChange={(e) => setForceRun(e.target.checked)} disabled={isRunning} />
            Regenerate answers (otherwise re-use saved ones)
          </label>
        )}
      </div>

      {payload && !payload.gemini_configured && (
        <p className="notice">
          {hasResults
            ? "You are viewing the saved results. No Gemini API key is needed to see them."
            : "No saved results found. Add GEMINI_API_KEY to backend/.env to run the comparison."}
        </p>
      )}
      {error && <p role="alert" className="error">{error}</p>}

      {job && (job.running || job.phase === "error") && (
        <div className="progress-box" aria-live="polite">
          <div className="progress-head">
            <strong>{job.phase === "error" ? "Run error" : `Phase: ${job.phase}`}</strong>
            <span>{job.completed}/{job.total || 60} ({pctDone}%)</span>
          </div>
          <div className="bar-track">
            <div className={`bar-fill ${job.phase === "error" ? "bad" : "brand"}`} style={{ width: `${pctDone}%` }} />
          </div>
          <p className="muted small">{job.error || job.message}</p>
        </div>
      )}

      {!hasResults && !loading && !isRunning && payload?.gemini_configured && (
        <p className="notice">No saved results yet. Click <b>Run comparison</b> to generate and verify answers.</p>
      )}

      <p className="notice">
        <strong>How to read this:</strong> <b className="ok">Supported</b> = a PubMed/WHO sentence confirms the claim.{" "}
        <b className="bad">Contradicted</b> = a retrieved sentence conflicts with it (worth a human check: the
        verifier can confuse a related-but-different finding with a contradiction).{" "}
        <b className="warn">Unsupported</b> = no retrieved sentence clearly confirmed or refuted it, which is{" "}
        <i>not</i> the same as false. Evidence support is not a clinical accuracy score.
      </p>

      <div className="cmp-grid" style={cols}>
        {models.map((m) => (
          <ModelCard key={m.key} model={m} stats={statsOf(m.key)} best={m.key === bestKey} />
        ))}
      </div>

      <ComparisonCharts models={models} statsOf={statsOf} />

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
              {models.map((m) => (
                <th key={m.key}>{prettyName(m.model_version)}</th>
              ))}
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
                    {models.map((m) => (
                      <td key={m.key}>{summaryBadge(row.results?.[m.key])}</td>
                    ))}
                    <td>
                      <button type="button" className="ghost small-btn" onClick={() => setExpandedId(isOpen ? null : row.id)}>
                        {isOpen ? "Hide" : "Inspect"}
                      </button>
                    </td>
                  </tr>
                  {isOpen && (
                    <tr className="detail-row">
                      <td colSpan={4 + models.length}>
                        <div className="detail-split" style={cols}>
                          {models.map((m) => (
                            <AnswerDetail key={m.key} title={prettyName(m.model_version)} record={row.results?.[m.key]} />
                          ))}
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
