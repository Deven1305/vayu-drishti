"use client";
import { useEffect, useState } from "react";
import { api } from "../lib/api";

const PERSONAS = [
  ["citizen", "Citizen"], ["children", "Children"], ["students", "Students"],
  ["elderly", "Elderly"], ["pregnant", "Pregnant"], ["heart_patient", "Heart patient"],
  ["asthma_copd", "Asthma / COPD"], ["outdoor_worker", "Outdoor worker"],
  ["athlete", "Athlete"], ["commuter", "Commuter"],
  ["traffic_police", "Traffic police"], ["school", "School"],
];
const LANGS = [
  ["en", "English"], ["hi", "हिन्दी"], ["mr", "मराठी"], ["ta", "தமிழ்"],
  ["bn", "বাংলা"], ["te", "తెలుగు"], ["gu", "ગુજરાતી"], ["kn", "ಕನ್ನಡ"],
  ["pa", "ਪੰਜਾਬੀ"], ["ur", "اردو"], ["ml", "മലയാളം"], ["or", "ଓଡ଼ିଆ"],
];
const LEVEL_COLOR = { safe: "#22c55e", caution: "#eab308", warn: "#f97316", danger: "#ef4444" };

export default function Advisor({ slug }) {
  const [persona, setPersona] = useState("citizen");
  const [lang, setLang] = useState("en");
  const [lead, setLead] = useState(1);
  const [data, setData] = useState(null);

  useEffect(() => {
    setData(null);
    api.advisory(slug, lead, persona, lang).then(setData).catch(() => setData({ error: true }));
  }, [slug, persona, lang, lead]);

  return (
    <div className="panel">
      <h3>Citizen Advisory</h3>
      <div style={{ marginBottom: 8 }}>
        <div style={{ fontSize: 11, color: "#8b97b3", marginBottom: 4 }}>Persona</div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
          {PERSONAS.map(([k, l]) => (
            <button key={k} className="tab" onClick={() => setPersona(k)}
              style={{ border: persona === k ? "1px solid #38bdf8" : "1px solid #26304d",
                color: persona === k ? "#38bdf8" : "#8b97b3", fontSize: 12 }}>{l}</button>
          ))}
        </div>
      </div>
      <div style={{ marginBottom: 8 }}>
        <div style={{ fontSize: 11, color: "#8b97b3", marginBottom: 4 }}>Language</div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
          {LANGS.map(([k, l]) => (
            <button key={k} className="tab" onClick={() => setLang(k)}
              style={{ border: lang === k ? "1px solid #38bdf8" : "1px solid #26304d",
                color: lang === k ? "#38bdf8" : "#8b97b3", fontSize: 12 }}>{l}</button>
          ))}
        </div>
      </div>
      <div style={{ marginBottom: 10 }}>
        <div style={{ fontSize: 11, color: "#8b97b3", marginBottom: 4 }}>Forecast day</div>
        {[1, 2, 3].map((l) => (
          <button key={l} className="tab" onClick={() => setLead(l)}
            style={{ padding: "2px 10px", marginRight: 4,
              border: lead === l ? "1px solid #38bdf8" : "1px solid #26304d",
              color: lead === l ? "#38bdf8" : "#8b97b3" }}>+{l}d</button>
        ))}
      </div>

      {!data ? <div className="loading">generating…</div> : data.error ? (
        <div className="loading">advisory unavailable</div>
      ) : (
        <div style={{ background: "var(--panel2)", borderRadius: 10, padding: 14,
          borderLeft: `4px solid ${LEVEL_COLOR[data.level] || "#64748b"}` }}>
          <div style={{ fontSize: 15, fontWeight: 700, marginBottom: 6 }}>{data.headline}</div>
          <div style={{ fontSize: 13, lineHeight: 1.5, color: "#c9d3e8" }}>{data.body}</div>
          <div style={{ marginTop: 10, fontSize: 11, color: "#8b97b3" }}>
            AQI {Math.round(data.aqi)} · {data.category} · generated from the model JSON
            (numbers never invented by an LLM).
          </div>
        </div>
      )}
    </div>
  );
}
