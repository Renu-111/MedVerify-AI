import { useEffect, useMemo, useState } from "react";

const LABEL = { SUPPORTED: "Supported", UNSUPPORTED: "Unsupported", CONTRADICTED: "Contradicted" };
const MAX_DEFAULT = 4;

// "meta/llama-3.3-70b-instruct" -> { name: "Llama 3.3 70b Instruct", vendor: "meta" }
export function modelLabel(id) {
  const [vendor, rest] = String(id).includes("/") ? String(id).split("/", 2) : ["", String(id)];
  const name = rest
    .split("-")
    .map((w) => (/^\d+(\.\d+)?b$/i.test(w) ? w.toUpperCase() : w.charAt(0).toUpperCase() + w.slice(1)))
    .join(" ");
  return { name, vendor };
}

function pct(n, total) {
  return total ? Math.round((n / total) * 100) : 0;
}

function SupportBar({ summary }) {
  const s = summary || {};
  const total = (s.SUPPORTED || 0) + (s.UNSUPPORTED || 0) + (s.CONTRADICTED || 0);
  if (!total) return <div className="sbar empty" />;
  return (
    <div className="sbar" title={`${s.SUPPORTED || 0} supported · ${s.UNSUPPORTED || 0} unsupported · ${s.CONTRADICTED || 0} contradicted`}>
      <span className="ok" style={{ width: `${pct(s.SUPPORTED, total)}%` }} />
      <span className="warn" style={{ width: `${pct(s.UNSUPPORTED, total)}%` }} />
      <span className="bad" style={{ width: `${pct(s.CONTRADICTED, total)}%` }} />
    </div>
  );
}

function ModelResult({ model, row, state, onRerun, disabled }) {
  const { name, vendor } = modelLabel(model);
  const s = row?.summary || {};
  return (
    <article className={`arena-card ${state || (row ? "done" : "idle")}`}>
      <header>
        <div>
          <h3>{name}</h3>
          <span className="muted small">{vendor}</span>
        </div>
        {state === "running" ? (
          <span className="pill run"><i className="spin" /> Answering &amp; checking…</span>
        ) : state === "queued" ? (
          <span className="pill">Waiting…</span>
        ) : row?.status === "ok" ? (
          <button type="button" className="ghost small-btn" onClick={onRerun} disabled={disabled}>Re-run</button>
        ) : null}
      </header>

      {!row && state !== "running" && state !== "queued" && <p className="muted small">Not run for this question yet.</p>}

      {row?.status === "error" && <p className="error small">{row.error}</p>}

      {row?.status === "ok" && (
        <>
          <div className="arena-stats">
            <span className="ok"><b>{s.SUPPORTED || 0}</b> supported</span>
            <span className="warn"><b>{s.UNSUPPORTED || 0}</b> unsupported</span>
            <span className="bad"><b>{s.CONTRADICTED || 0}</b> contradicted</span>
            <span className="muted">{row.response_time_ms != null ? `${(row.response_time_ms / 1000).toFixed(1)} s` : ""}</span>
          </div>
          <SupportBar summary={s} />
          <details className="arena-answer">
            <summary>Model's answer</summary>
            <p>{row.answer}</p>
          </details>
          {row.verification_status !== "verified" && <p className="error small">{row.error}</p>}
          {(row.claims || []).map((c, i) => (
            <div key={i} className={`claim ${c.label}`}>
              <header>
                <span className="badge">{LABEL[c.label] || c.label}</span>
                <span className="conf">{Math.round((c.confidence || 0) * 100)}%</span>
              </header>
              <p className="claim-text">{c.claim}</p>
              {c.evidence?.length > 0 && (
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
              )}
            </div>
          ))}
        </>
      )}
    </article>
  );
}

function DashCard({ model, st, best }) {
  const { name, vendor } = modelLabel(model);
  return (
    <article className={`cmp-card ${best ? "best" : ""}`}>
      <header className="cmp-card-head">
        <div>
          <h3>{name}</h3>
          <span className="muted small">{vendor} · <code>{model}</code></span>
        </div>
        {best && <span className="pill ok">Best evidence support</span>}
      </header>
      <div className="cmp-kpis">
        <div>
          <span className="kpi-label">Supported</span>
          <strong className="kpi-val ok">{st.supported_pct.toFixed(1)}%</strong>
          <span className="muted small">{st.supported_claims} claims</span>
        </div>
        <div>
          <span className="kpi-label">Contradicted</span>
          <strong className="kpi-val bad">{st.contradicted_pct.toFixed(1)}%</strong>
          <span className="muted small">{st.contradicted_claims} claims</span>
        </div>
        <div>
          <span className="kpi-label">Unsupported</span>
          <strong className="kpi-val warn">{st.unsupported_pct.toFixed(1)}%</strong>
          <span className="muted small">{st.unsupported_claims} claims</span>
        </div>
      </div>
      <footer className="cmp-card-foot muted small">
        <span>Total claims: <b>{st.total_claims}</b></span>
        <span>Avg response: <b>{st.avg_response_time_ms != null ? `${(st.avg_response_time_ms / 1000).toFixed(1)} s` : "N/A"}</b></span>
        <span>Questions done: <b>{st.questions_answered_ok}</b></span>
      </footer>
    </article>
  );
}

function DashBars({ title, rows, value, format, cls, max }) {
  const vals = rows.map((r) => value(r) || 0);
  const top = max ?? Math.max(1, ...vals);
  return (
    <div className="bar-group">
      <div className="bar-group-title">{title}</div>
      {rows.map((r, i) => (
        <div key={r.m} className="bar-row">
          <span className="bar-who" title={r.m}>{modelLabel(r.m).name}</span>
          <div className="bar-track">
            <div className={`bar-fill ${cls}`} style={{ width: `${Math.min(100, (vals[i] / top) * 100)}%` }} />
          </div>
          <span className="bar-num">{format(vals[i])}</span>
        </div>
      ))}
    </div>
  );
}

export default function NvidiaArena({ apiBase }) {
  const [catalog, setCatalog] = useState(null); // {configured, available, suggested, error}
  const [data, setData] = useState(null); // saved results
  const [selected, setSelected] = useState([]);
  const [qIndex, setQIndex] = useState(0);
  const [custom, setCustom] = useState("");
  const [useCustom, setUseCustom] = useState(false);
  const [running, setRunning] = useState({}); // model -> "queued" | "running"
  const [error, setError] = useState("");
  const [customResultId, setCustomResultId] = useState(null); // id the backend gave the custom question

  async function loadResults() {
    const res = await fetch(`${apiBase}/api/nvidia/results`);
    setData(await res.json());
  }

  async function loadModels(refresh = false) {
    try {
      const res = await fetch(`${apiBase}/api/nvidia/models${refresh ? "?refresh=1" : ""}`);
      const j = await res.json();
      setCatalog(j);
      const valid = new Set([...(j.suggested || []), ...(j.available || [])]);
      setSelected((prev) => {
        const kept = j.available?.length ? prev.filter((m) => valid.has(m)) : prev;
        return kept.length ? kept : (j.suggested || []).slice(0, MAX_DEFAULT);
      });
    } catch (e) {
      setError(`Could not reach the backend: ${e.message}`);
    }
  }

  useEffect(() => {
    loadModels();
    loadResults().catch((e) => setError(e.message));
  }, []);

  const questions = data?.questions || [];
  const q = questions[qIndex];
  const currentId = useCustom ? null : q?.id;
  const savedForQ = (currentId && data?.results?.[currentId]) || {};
  const busy = Object.keys(running).length > 0;

  const allModels = useMemo(() => {
    const avail = catalog?.available?.length ? catalog.available : catalog?.suggested || [];
    return Array.from(new Set([...(catalog?.suggested || []), ...avail]));
  }, [catalog]);
  const recommended = (catalog?.suggested || []).filter((m) => !selected.includes(m));
  const others = allModels.filter((m) => !selected.includes(m) && !(catalog?.suggested || []).includes(m));

  function toggle(m) {
    setSelected((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));
  }
  function move(m, dir) {
    setSelected((prev) => {
      const i = prev.indexOf(m), j = i + dir;
      if (i < 0 || j < 0 || j >= prev.length) return prev;
      const next = [...prev];
      [next[i], next[j]] = [next[j], next[i]];
      return next;
    });
  }

  async function runModels(models) {
    if (!models.length) return;
    setError("");
    const body = useCustom ? { question: custom.trim() } : { question_id: currentId };
    if (useCustom && !body.question) {
      setError("Type a custom question first.");
      return;
    }
    setRunning(Object.fromEntries(models.map((m) => [m, "queued"])));
    for (const m of models) {
      // One model at a time: keeps within the free 40 requests/minute and shows results as they arrive.
      setRunning((prev) => ({ ...prev, [m]: "running" }));
      try {
        const res = await fetch(`${apiBase}/api/nvidia/compare`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...body, model: m }),
        });
        const row = await res.json();
        if (!res.ok) throw new Error(row.error || `HTTP ${res.status}`);
        setData((prev) => {
          const next = { ...(prev || {}), results: { ...(prev?.results || {}) } };
          next.results[row.question_id] = { ...(next.results[row.question_id] || {}), [m]: row };
          return next;
        });
        if (useCustom) setCustomResultId(row.question_id);
      } catch (e) {
        setError(`${modelLabel(m).name}: ${e.message}`);
      }
      setRunning((prev) => {
        const next = { ...prev };
        delete next[m];
        return next;
      });
    }
    loadResults();
  }

  const shownResults = useCustom ? (customResultId && data?.results?.[customResultId]) || {} : savedForQ;
  const shownModels = Array.from(new Set([...selected, ...Object.keys(shownResults)]));

  // Scoreboard: rank models by supported %, then fewer contradictions.
  const board = Object.entries(data?.stats || {})
    .map(([m, s]) => ({ m, ...s }))
    .filter((r) => r.questions_answered_ok > 0)
    .sort((a, b) => b.supported_pct - a.supported_pct || a.contradicted_pct - b.contradicted_pct);

  const doneCount = (id) => Object.values(data?.results?.[id] || {}).filter((r) => r.status === "ok").length;

  return (
    <section className="arena">
      <header className="arena-hero">
        <div>
          <h1>NVIDIA Model Arena</h1>
          <p className="muted">
            Pick a question, pick models, and compare them <b>one question at a time</b>. Each model's answer is split
            into claims and checked against live PubMed research and WHO guidelines.
          </p>
        </div>
        <div className="arena-status">
          {catalog?.configured ? (
            <span className="pill ok">NVIDIA key connected</span>
          ) : (
            <span className="pill warn">NVIDIA key missing</span>
          )}
          <span className="muted small">Free tier: 40 requests / minute. Models run one by one.</span>
        </div>
      </header>

      {catalog && !catalog.configured && (
        <p className="notice">
          Add your key to <code>backend/.env</code> as <code>NVIDIA_API_KEY=nvapi-…</code> and save, then click{" "}
          <button type="button" className="ghost small-btn" onClick={() => { loadModels(true); loadResults(); }}>
            Reload
          </button>{" "}
          (no restart needed).
        </p>
      )}
      {catalog?.error && catalog.configured && <p className="error">{catalog.error}</p>}
      {error && <p role="alert" className="error">{error}</p>}

      {board.length > 0 && (
        <section className="arena-dash" aria-label="NVIDIA dashboard">
          <div className="dash-head">
            <h2>Dashboard</h2>
            <span className="muted small">
              {board.length} models · {Object.keys(data?.results || {}).length} questions compared so far · updates after every run
            </span>
          </div>
          <div className="cmp-grid">
            {board.map((r, i) => (
              <DashCard key={r.m} model={r.m} st={r} best={i === 0 && board.length > 1 && r.total_claims > 0} />
            ))}
          </div>
          <section className="cmp-charts" aria-label="Side-by-side comparison charts">
            <div className="chart-box">
              <h3>Claim verification rates</h3>
              <DashBars title="Supported %" rows={board} value={(r) => r.supported_pct} format={(v) => `${v.toFixed(1)}%`} cls="ok" max={100} />
              <DashBars title="Contradicted %" rows={board} value={(r) => r.contradicted_pct} format={(v) => `${v.toFixed(1)}%`} cls="bad" max={100} />
              <DashBars title="Unsupported %" rows={board} value={(r) => r.unsupported_pct} format={(v) => `${v.toFixed(1)}%`} cls="warn" max={100} />
            </div>
            <div className="chart-box">
              <h3>Volume &amp; speed</h3>
              <DashBars title="Questions done" rows={board} value={(r) => r.questions_answered_ok} format={(v) => String(v)} cls="brand" />
              <DashBars title="Claims extracted" rows={board} value={(r) => r.total_claims} format={(v) => String(v)} cls="brand" />
              <DashBars title="Average response time" rows={board} value={(r) => r.avg_response_time_ms} format={(v) => (v ? `${(v / 1000).toFixed(1)} s` : "N/A")} cls="brand" />
            </div>
          </section>
        </section>
      )}

      <div className="arena-layout">
        {/* ---------- Question rail ---------- */}
        <aside className="arena-rail" aria-label="Questions">
          <div className="rail-head">
            <strong>Questions</strong>
            <span className="muted small">{questions.filter((x) => doneCount(x.id)).length}/{questions.length} done</span>
          </div>
          <ol>
            {questions.map((x, i) => {
              const n = doneCount(x.id);
              return (
                <li key={x.id}>
                  <button
                    type="button"
                    className={!useCustom && i === qIndex ? "on" : ""}
                    onClick={() => { setUseCustom(false); setQIndex(i); }}
                    disabled={busy}
                  >
                    <span className={`dot ${n ? (n >= selected.length ? "full" : "part") : ""}`} />
                    <span className="rail-q">
                      <span className="rail-id">{String(i + 1).padStart(2, "0")}</span> {x.category}
                    </span>
                    {n > 0 && <span className="rail-n">{n}</span>}
                  </button>
                </li>
              );
            })}
          </ol>
          <button
            type="button"
            className={`rail-custom ${useCustom ? "on" : ""}`}
            onClick={() => setUseCustom(true)}
            disabled={busy}
          >
            + Your own question
          </button>
        </aside>

        {/* ---------- Main panel ---------- */}
        <div className="arena-main">
          <div className="arena-question">
            {useCustom ? (
              <label>
                Your question
                <input value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="e.g. Is paracetamol safe in pregnancy?" />
              </label>
            ) : q ? (
              <>
                <span className="chip">{q.category}</span>
                <h2>
                  <span className="muted">Q{qIndex + 1}.</span> {q.question}
                </h2>
              </>
            ) : (
              <p className="muted">Loading questions…</p>
            )}
            {!useCustom && (
              <div className="qnav">
                <button type="button" className="ghost small-btn" disabled={busy || qIndex === 0} onClick={() => setQIndex(qIndex - 1)}>← Previous</button>
                <button type="button" className="ghost small-btn" disabled={busy || qIndex >= questions.length - 1} onClick={() => setQIndex(qIndex + 1)}>Next →</button>
              </div>
            )}
          </div>

          <div className="arena-models">
            <div className="models-head">
              <strong>Models to compare</strong>
              <span className="muted small">{selected.length} selected</span>
            </div>
            <div className="model-add">
              <select
                value=""
                onChange={(e) => e.target.value && toggle(e.target.value)}
                disabled={busy || !allModels.length}
                aria-label="Add an NVIDIA model"
              >
                <option value="">+ Add a model ({recommended.length + others.length} more available)…</option>
                {recommended.length > 0 && (
                  <optgroup label="Recommended (tested, answer medical questions)">
                    {recommended.map((m) => (
                      <option key={m} value={m}>{modelLabel(m).name} ({modelLabel(m).vendor})</option>
                    ))}
                  </optgroup>
                )}
                {others.length > 0 && (
                  <optgroup label="Other models (untested: some may not respond)">
                    {others.map((m) => (
                      <option key={m} value={m}>{modelLabel(m).name} ({modelLabel(m).vendor})</option>
                    ))}
                  </optgroup>
                )}
              </select>
              <button type="button" className="ghost small-btn" disabled={busy} onClick={() => setSelected((catalog?.suggested || []).slice(0, MAX_DEFAULT))}>Reset</button>
              <button type="button" className="ghost small-btn" disabled={busy || !selected.length} onClick={() => setSelected([])}>Clear</button>
            </div>
            {selected.length === 0 ? (
              <p className="muted small">No models selected. Pick one from the dropdown above.</p>
            ) : (
              <ol className="sel-list">
                {selected.map((m, i) => {
                  const st = data?.stats?.[m];
                  return (
                    <li key={m} className={running[m] || ""}>
                      <span className="sel-n">{i + 1}</span>
                      <span className="sel-name">
                        <b>{modelLabel(m).name}</b> <span className="muted small">{modelLabel(m).vendor}</span>
                      </span>
                      <span className="sel-state small">
                        {running[m] === "running" ? <span className="pill run"><i className="spin" /> running</span>
                          : running[m] === "queued" ? <span className="muted">waiting</span>
                          : shownResults[m]?.status === "ok" ? <span className="ok">✓ done</span>
                          : shownResults[m]?.status === "error" ? <span className="bad">error</span>
                          : <span className="muted">not run</span>}
                      </span>
                      <span className="muted small sel-stat">{st ? `${st.supported_pct.toFixed(0)}% supported overall` : ""}</span>
                      <span className="sel-act">
                        <button type="button" className="icon-btn" title="Move up" aria-label={`Move ${m} up`} disabled={busy || i === 0} onClick={() => move(m, -1)}>↑</button>
                        <button type="button" className="icon-btn" title="Move down" aria-label={`Move ${m} down`} disabled={busy || i === selected.length - 1} onClick={() => move(m, 1)}>↓</button>
                        <button type="button" className="icon-btn" title="Remove" aria-label={`Remove ${m}`} disabled={busy} onClick={() => toggle(m)}>✕</button>
                      </span>
                    </li>
                  );
                })}
              </ol>
            )}
            <div className="row">
              <button
                type="button"
                className="primary"
                disabled={busy || !selected.length || !catalog?.configured}
                onClick={() => runModels(selected)}
              >
                {busy ? `Running… (${Object.values(running).filter((v) => v === "queued").length} waiting)` : `Compare this question (${selected.length} models)`}
              </button>
            </div>
          </div>

          <div className="arena-grid">
            {shownModels.map((m) => (
              <ModelResult
                key={m}
                model={m}
                row={shownResults[m]}
                state={running[m]}
                disabled={busy}
                onRerun={() => runModels([m])}
              />
            ))}
          </div>
        </div>
      </div>

      {/* ---------- Scoreboard ---------- */}
      <section className="arena-board">
        <h2>Scoreboard <span className="muted small">(all questions compared so far)</span></h2>
        {board.length === 0 ? (
          <p className="muted">No results yet. Compare a question to start the scoreboard.</p>
        ) : (
          <div className="table-wrap">
            <table className="cmp-table">
              <thead>
                <tr>
                  <th>#</th><th>Model</th><th>Questions</th><th>Claims</th>
                  <th>Supported</th><th>Contradicted</th><th>Unsupported</th><th>Avg time</th>
                </tr>
              </thead>
              <tbody>
                {board.map((r, i) => (
                  <tr key={r.m}>
                    <td>{i + 1}</td>
                    <td><b>{modelLabel(r.m).name}</b> <span className="muted small">{modelLabel(r.m).vendor}</span></td>
                    <td>{r.questions_answered_ok}</td>
                    <td>{r.total_claims}</td>
                    <td className="ok"><b>{r.supported_pct.toFixed(1)}%</b></td>
                    <td className="bad">{r.contradicted_pct.toFixed(1)}%</td>
                    <td className="warn">{r.unsupported_pct.toFixed(1)}%</td>
                    <td>{r.avg_response_time_ms != null ? `${(r.avg_response_time_ms / 1000).toFixed(1)} s` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="muted small">
          Supported = a PubMed/WHO sentence confirms the claim. Contradicted = flagged for a human check. Unsupported = no
          clear confirmation found (not the same as false).
        </p>
      </section>
    </section>
  );
}
