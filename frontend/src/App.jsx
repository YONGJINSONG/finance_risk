import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
const POLL_MS = Number(import.meta.env.VITE_POLL_INTERVAL_MS || 4000);

const formatPct = (value) => `${(Number(value || 0) * 100).toFixed(1)}%`;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function Gauge({ value = 0, label = "NORMAL" }) {
  const safe = clamp(Number(value || 0), 0, 1);
  const angle = -135 + safe * 270;
  const cx = 90;
  const cy = 90;
  const radius = 70;
  const point = (deg, r) => {
    const rad = (deg * Math.PI) / 180;
    return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
  };
  const segment = (start, end, stroke) => {
    const [x1, y1] = point(start, radius);
    const [x2, y2] = point(end, radius);
    const largeArc = end - start > 180 ? 1 : 0;
    return (
      <path
        d={`M ${x1} ${y1} A ${radius} ${radius} 0 ${largeArc} 1 ${x2} ${y2}`}
        fill="none"
        stroke={stroke}
        strokeWidth="12"
        strokeLinecap="round"
      />
    );
  };
  const [nx, ny] = point(angle, radius - 12);
  return (
    <svg viewBox="0 0 180 150" className="gauge">
      {segment(-135, -45, "#2a8f58")}
      {segment(-45, 45, "#ca9c19")}
      {segment(45, 135, "#dd5b36")}
      <line x1={cx} y1={cy} x2={nx} y2={ny} stroke="#f2e9dc" strokeWidth="3" />
      <circle cx={cx} cy={cy} r="7" fill="#f2e9dc" />
      <text x={cx} y="126" textAnchor="middle" className="gauge-label">
        {label}
      </text>
      <text x={cx} y="144" textAnchor="middle" className="gauge-value">
        {formatPct(safe)}
      </text>
    </svg>
  );
}

function TrendChart({ values }) {
  const pts = values?.length ? values : [0];
  const max = Math.max(...pts, 1);
  const min = Math.min(...pts, 0);
  const range = max - min || 1;
  const path = pts
    .map((value, index) => {
      const x = (index / Math.max(pts.length - 1, 1)) * 100;
      const y = 100 - ((value - min) / range) * 100;
      return `${index === 0 ? "M" : "L"} ${x} ${y}`;
    })
    .join(" ");
  return (
    <svg viewBox="0 0 100 100" className="trend-chart" preserveAspectRatio="none">
      <defs>
        <linearGradient id="trendFill" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor="rgba(241, 166, 59, 0.8)" />
          <stop offset="100%" stopColor="rgba(241, 166, 59, 0.05)" />
        </linearGradient>
      </defs>
      <path d={`${path} L 100 100 L 0 100 Z`} fill="url(#trendFill)" />
      <path d={path} fill="none" stroke="#f1a63b" strokeWidth="2.4" />
    </svg>
  );
}

function StatusPill({ label, tone = "neutral" }) {
  return <span className={`pill pill-${tone}`}>{label}</span>;
}

function MetricCard({ title, value, note }) {
  return (
    <div className="metric-card">
      <span className="eyebrow">{title}</span>
      <strong>{value}</strong>
      <span className="metric-note">{note}</span>
    </div>
  );
}

async function fetchJson(path, options) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  if (response.status === 204) {
    return null;
  }
  return response.json();
}

export default function App() {
  const [mode, setMode] = useState("synthetic");
  const [status, setStatus] = useState(null);
  const [latest, setLatest] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const lastGood = useRef({ status: null, latest: null, history: [] });
  const modeDirtyRef = useRef(false);

  const load = async () => {
    try {
      const [health, latestData, historyData] = await Promise.all([
        fetchJson("/api/health"),
        fetchJson("/api/ews/latest"),
        fetchJson("/api/ews/history?limit=60")
      ]);
      setStatus(health.pipeline);
      setLatest(latestData);
      setHistory(historyData);
      if (!modeDirtyRef.current) {
        setMode(health.pipeline.requested_mode || "synthetic");
      }

      setError("");
      lastGood.current = { status: health.pipeline, latest: latestData, history: historyData };
    } catch (err) {
      setError(err.message);
      setStatus(lastGood.current.status);
      setLatest(lastGood.current.latest);
      setHistory(lastGood.current.history);
    }
  };

  useEffect(() => {
    load();
    const id = window.setInterval(load, POLL_MS);
    return () => window.clearInterval(id);
  }, []);

  const startPipeline = async () => {
    setBusy(true);
    try {
      await fetchJson("/api/pipeline/start", {
        method: "POST",
        body: JSON.stringify({ mode, interval_sec: 4 })
      });
      modeDirtyRef.current = false;
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const stopPipeline = async () => {
    setBusy(true);
    try {
      await fetchJson("/api/pipeline/stop", { method: "POST" });
      modeDirtyRef.current = false;
      await load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const trendValues = useMemo(() => history.map((item) => item.combined), [history]);
  const statusTone = latest?.level === "CRISIS" ? "red" : latest?.level === "WARNING" ? "amber" : "neutral";

  return (
    <main className="shell">
      <section className="hero">
        <div>
          <p className="eyebrow">Finance Risk MVP</p>
          <h1>Systemic Risk Early Warning Dashboard</h1>
          <p className="hero-copy">
            SRR graph risk, PMC feature signals, and pipeline controls are unified behind the FastAPI
            service and a polling React client.
          </p>
        </div>
        <div className="hero-actions">
          <label className="field">
            <span>Mode</span>
            <select
              value={mode}
              onChange={(event) => {
                modeDirtyRef.current = true;
                setMode(event.target.value);
              }}
            >
              <option value="synthetic">Synthetic</option>
              <option value="live">Live</option>
            </select>
          </label>
          <div className="button-row">
            <button onClick={startPipeline} disabled={busy}>
              Start
            </button>
            <button className="secondary" onClick={stopPipeline} disabled={busy}>
              Stop
            </button>
            <button className="ghost" onClick={load} disabled={busy}>
              Refresh
            </button>
          </div>
          <div className="status-row">
            <StatusPill
              label={status?.running ? "Pipeline Running" : "Pipeline Idle"}
              tone={status?.running ? "green" : "neutral"}
            />
            <StatusPill label={latest?.level || "No Signal"} tone={statusTone} />
            {error ? <StatusPill label={`API Warning: ${error}`} tone="red" /> : null}
          </div>
        </div>
      </section>

      <section className="grid">
        <article className="panel hero-panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Current Combined Risk</p>
              <h2>{latest ? latest.timestamp : "Waiting for data"}</h2>
            </div>
            <StatusPill label={status?.effective_mode || "synthetic"} tone="neutral" />
          </div>
          <div className="gauge-wrap">
            <Gauge value={latest?.combined || 0} label={latest?.level || "NORMAL"} />
            <div className="metric-grid">
              <MetricCard title="SRR" value={formatPct(latest?.srr_prob)} note="Graph signal" />
              <MetricCard title="PMC" value={formatPct(latest?.pmc_prob)} note="Feature ensemble" />
              <MetricCard title="Fragility" value={(latest?.fragility || 0).toFixed(3)} note="Network stress" />
              <MetricCard title="Tick" value={String(latest?.tick || 0)} note="Current sequence" />
            </div>
          </div>
        </article>

        <article className="panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Recent 60 Ticks</p>
              <h2>Risk History</h2>
            </div>
            <span className="panel-caption">{history.length} points loaded</span>
          </div>
          <TrendChart values={trendValues} />
          <div className="history-strip">
            {(history.slice(-8) || []).map((item) => (
              <div key={`${item.tick}-${item.timestamp}`} className="history-chip">
                <span>#{item.tick}</span>
                <strong>{formatPct(item.combined)}</strong>
              </div>
            ))}
          </div>
        </article>

        <article className="panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">SRR Summary</p>
              <h2>Network Fragility & Nodes</h2>
            </div>
          </div>
          <div className="bar-block">
            <span>Fragility</span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${(latest?.fragility || 0) * 100}%` }} />
            </div>
            <strong>{(latest?.fragility || 0).toFixed(3)}</strong>
          </div>
          <div className="list-table">
            {(latest?.top_nodes || []).map((node) => (
              <div key={node.ticker} className="list-row">
                <div>
                  <strong>{node.ticker}</strong>
                  <span>{node.sector}</span>
                </div>
                <span>{node.score.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </article>

        <article className="panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">PMC Summary</p>
              <h2>Top Feature Signals</h2>
            </div>
          </div>
          <div className="list-table">
            {(latest?.top_features || []).map((feature) => (
              <div key={feature.feature} className="list-row">
                <div>
                  <strong>{feature.feature}</strong>
                  <span>SHAP-style contribution</span>
                </div>
                <span>{feature.score.toFixed(4)}</span>
              </div>
            ))}
          </div>
        </article>

        <article className="panel status-panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Operations</p>
              <h2>Alerts & Pipeline State</h2>
            </div>
          </div>
          <div className="metric-grid">
            <MetricCard title="Requested Mode" value={status?.requested_mode || "-"} note="Operator input" />
            <MetricCard title="Effective Mode" value={status?.effective_mode || "-"} note="Runtime mode" />
            <MetricCard title="Interval" value={`${status?.interval_sec || 0}s`} note="Polling cadence" />
            <MetricCard title="Errors" value={status?.last_error ? "1" : "0"} note="Last runtime error" />
          </div>
          <div className="alerts">
            {(status?.alerts || []).map((alert, index) => (
              <div key={`${alert.timestamp}-${index}`} className="alert-row">
                <span>{alert.timestamp}</span>
                <strong>{alert.level}</strong>
                <p>{alert.message}</p>
              </div>
            ))}
          </div>
        </article>
      </section>
    </main>
  );
}


