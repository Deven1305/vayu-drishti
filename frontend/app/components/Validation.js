"use client";
import { useEffect, useState } from "react";
import { api } from "../lib/api";

// Ground-truth validation panel: % error (MAPE), MAE, correlation per lead —
// every number computed live from stored forecasts joined to what actually
// happened, plus the frozen 2026 test metrics. Never collapses to a blanket
// "unavailable": each layer reports its own status so you can see WHAT is
// missing (matched days vs API down) and what to do about it.
export default function Validation({ slug }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);

  const load = () => {
    setData(null); setErr(null);
    api.validation(slug).then(setData).catch((e) => setErr(String(e)));
  };
  useEffect(load, [slug]);

  if (err) return (
    <div className="panel">
      <h3>Ground-truth validation</h3>
      <div style={{ fontSize: 12, color: "#eab308", lineHeight: 1.6 }}>
        The validation endpoint did not respond ({err}).<br />
        Most common cause: the FastAPI backend on :8000 is an old process from
        before this route existed — restart it:
        <code style={{ display: "block", background: "var(--panel2)", padding: "6px 8px",
          borderRadius: 6, margin: "6px 0" }}>
          conda run -n aqi python -m uvicorn 04_serve.api:app --port 8000
        </code>
        <button className="btn-sm" onClick={load}>↻ Retry</button>
      </div>
    </div>
  );
  if (!data) return <div className="loading">computing backtest vs ground truth…</div>;

  const gradeColor = (m) => (m < 30 ? "#22c55e" : m < 60 ? "#eab308" : "#ef4444");

  return (
    <>
      <div className="panel">
        <h3>Backtest vs Ground Truth · {slug}</h3>
        {Object.keys(data.leads || {}).length === 0 ? (
          <div style={{ fontSize: 12, color: "#8b97b3", lineHeight: 1.6 }}>
            {data.reason || "Not enough matched forecast/observation days yet."}
          </div>
        ) : Object.entries(data.leads).map(([k, v]) => (
          <div key={k} style={{ marginBottom: 10, background: "var(--panel2)",
            borderRadius: 8, padding: "8px 12px" }}>
            <div style={{ fontWeight: 700, marginBottom: 4 }}>{k} <span style={{
              color: "#8b97b3", fontWeight: 400, fontSize: 12 }}>· {v.n_days} matched days</span></div>
            <div className="stat"><span>Mean abs error</span><span>{v.mae_ugm3} µg/m³</span></div>
            <div className="stat"><span>Percent error (MAPE)</span>
              <span style={{ color: gradeColor(v.mape_pct), fontWeight: 700 }}>
                {v.mape_pct}%</span></div>
            <div className="stat"><span>Correlation (pred vs actual)</span><span>{v.corr_r}</span></div>
            {v.category_within1_pct != null && (
              <div className="stat"><span>AQI category within ±1</span>
                <span>{v.category_within1_pct}%</span></div>
            )}
            <div className="stat"><span>Mean observed / predicted</span>
              <span>{v.mean_observed} / {v.mean_predicted} µg/m³</span></div>
          </div>
        ))}
      </div>
      {data.test_2026 && (
        <div className="panel">
          <h3>Frozen 2026 test (all-India, untouched)</h3>
          {Object.entries(data.test_2026).map(([k, v]) => (
            <div className="stat" key={k}>
              <span>{k}</span>
              <span>R² {v.r2} · skill {v.skill_vs_persistence >= 0 ? "+" : ""}{v.skill_vs_persistence}
                &nbsp;· cat±1 {(v.category_within1 * 100).toFixed(0)}%</span>
            </div>
          ))}
          <div style={{ fontSize: 11, color: "#64748b", marginTop: 8, lineHeight: 1.5 }}>
            “skill” = error reduction vs the persistence baseline (tomorrow = today);
            “cat±1” = forecasts within one CPCB AQI category of the truth.
          </div>
        </div>
      )}
      <div className="panel">
        <h3>Provenance</h3>
        <div style={{ fontSize: 12, color: "#8b97b3", lineHeight: 1.6 }}>{data.note}</div>
      </div>
    </>
  );
}
