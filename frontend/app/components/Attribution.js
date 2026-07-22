"use client";
import { useEffect, useState } from "react";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip, Legend } from "recharts";
import { api } from "../lib/api";

const SRC_COLORS = {
  "Traffic": "#3b82f6", "Biomass / stubble fires": "#f97316",
  "Industry": "#a855f7", "Dust / construction": "#eab308",
  "Residential / waste": "#14b8a6",
};

export default function Attribution({ slug, onDrill }) {
  const [data, setData] = useState(null);
  const [lead, setLead] = useState(1);
  useEffect(() => {
    setData(null);
    api.attribution(slug, lead).then(setData).catch(() => setData({ error: true }));
  }, [slug, lead]);

  if (!data) return <div className="loading">computing SHAP attribution…</div>;
  if (data.error) return <div className="loading">attribution unavailable</div>;

  const pie = data.source_shares.map((s) => ({ name: s.label, value: +(s.share * 100).toFixed(1) }));

  return (
    <>
      <div className="panel">
        <h3>Source Attribution (SHAP)
          <span style={{ float: "right" }}>
            {[1, 2, 3].map((l) => (
              <button key={l} onClick={() => setLead(l)} className="tab"
                style={{ padding: "2px 8px", marginLeft: 4,
                  color: lead === l ? "#38bdf8" : "#8b97b3",
                  border: lead === l ? "1px solid #38bdf8" : "1px solid transparent" }}>+{l}d</button>
            ))}
          </span>
        </h3>
        <div style={{ textAlign: "center", marginBottom: 8 }}>
          <span style={{ color: "#8b97b3", fontSize: 13 }}>Dominant controllable source</span><br />
          <span style={{ fontSize: 20, fontWeight: 800, color: SRC_COLORS[data.dominant_label] || "#38bdf8" }}>
            {data.dominant_label}
          </span>
        </div>
        <ResponsiveContainer width="100%" height={230}>
          <PieChart>
            <Pie data={pie} dataKey="value" nameKey="name" cx="50%" cy="50%"
                 innerRadius={45} outerRadius={80} paddingAngle={2}>
              {pie.map((e, i) => <Cell key={i} fill={SRC_COLORS[e.name] || "#64748b"} />)}
            </Pie>
            <Tooltip formatter={(v) => `${v}%`}
              contentStyle={{ background: "#1a2138", border: "1px solid #26304d", borderRadius: 8, color: "#e6ebf5" }} />
            <Legend wrapperStyle={{ fontSize: 10 }} />
          </PieChart>
        </ResponsiveContainer>
        <div style={{ fontSize: 11, color: "#8b97b3", textAlign: "center", marginBottom: 6 }}>
          click a source to see the real sites on the map ↓
        </div>
        {data.source_shares.map((s) => (
          <div key={s.bucket} className="stat" style={{ cursor: "pointer" }}
               onClick={() => onDrill && onDrill(s.bucket, s.label)}>
            <span><span className="dot" style={{ background: SRC_COLORS[s.label] || "#64748b",
              display: "inline-block", marginRight: 6 }} />{s.label}</span>
            <span>{(s.share * 100).toFixed(0)}% ›</span>
          </div>
        ))}
      </div>

      <div className="panel">
        <h3>Conditions (not a controllable source)</h3>
        <div className="stat"><span>Meteorology (BLH, wind, rain…)</span>
          <span>{(data.meteorology_share * 100).toFixed(0)}%</span></div>
        <div className="stat"><span>Carryover (existing pollution load)</span>
          <span>{(data.carryover_share * 100).toFixed(0)}%</span></div>
        <div style={{ fontSize: 11, color: "#8b97b3", marginTop: 8 }}>{data.note}</div>
      </div>
    </>
  );
}
