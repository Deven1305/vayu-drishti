"use client";
import { useEffect, useState } from "react";
import { api } from "../lib/api";

export default function Enforcement({ slug, onDrill }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    setData(null);
    api.enforcement(slug).then(setData).catch(() => setData({ error: true }));
  }, [slug]);

  if (!data) return <div className="loading">ranking actions…</div>;
  if (data.error) return <div className="loading">enforcement unavailable</div>;
  const max = Math.max(...data.queue.map((q) => q.priority), 1e-6);

  return (
    <div className="panel">
      <h3>Enforcement Priority Queue</h3>
      <div style={{ fontSize: 12, color: "#8b97b3", marginBottom: 10 }}>
        priority = forecast severity × attribution share × actionability
        &nbsp;· +1d AQI {Math.round(data.forecast_aqi_t1)}
      </div>
      {data.queue.map((q, i) => (
        <div key={q.bucket} style={{ marginBottom: 10, cursor: "pointer" }}
             onClick={() => onDrill && onDrill(q.bucket, q.label)} title="click to see sites + inspector route">
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}>
            <span><b style={{ color: i === 0 ? "#38bdf8" : "#e6ebf5" }}>#{i + 1}</b> {q.label} ›</span>
            <span style={{ color: "#8b97b3" }}>
              share {(q.attribution_share * 100).toFixed(0)}% · act {q.actionability}
            </span>
          </div>
          <div style={{ height: 8, background: "#1a2138", borderRadius: 4, marginTop: 4, overflow: "hidden" }}>
            <div style={{ height: "100%", width: `${(q.priority / max) * 100}%`,
              background: i === 0 ? "linear-gradient(90deg,#0ea5e9,#6366f1)" : "#475569" }} />
          </div>
        </div>
      ))}
      <div style={{ marginTop: 8, fontSize: 13 }}>
        ✅ Recommended action today: <b style={{ color: "#38bdf8" }}>{data.recommended}</b>
      </div>
      <div style={{ fontSize: 11, color: "#8b97b3", marginTop: 6 }}>
        Actionability weights (doc 03 §5.2): dust/construction 0.9, waste 0.8, industry 0.7,
        traffic 0.5, fires 0.5 (advisory to state). City-level; site-level polygons are a drop-in.
      </div>
    </div>
  );
}
