"use client";
import { useState, useEffect } from "react";
import { api, aqiColorFromValue } from "../lib/api";

const LEVERS = [
  { key: "reduce_fires", label: "Suppress upwind fires", hint: "stubble/biomass" },
  { key: "reduce_traffic", label: "Cut traffic (NOx)", hint: "odd-even / transit" },
  { key: "reduce_industry", label: "Curb industry (SO₂/CO)", hint: "GRAP III closures" },
  { key: "reduce_dust", label: "Dust / construction control", hint: "halt construction" },
  { key: "improve_ventilation", label: "Boost ventilation", hint: "hypothetical wind/BLH" },
];

export default function Simulator({ slug }) {
  const [vals, setVals] = useState({});
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);

  // reset sliders + results whenever the selected city changes, so a run
  // always reflects the CURRENT city (bug fix: stale Delhi result on Mumbai)
  useEffect(() => { setVals({}); setRes(null); }, [slug]);

  const run = () => {
    setBusy(true);
    api.whatif(slug, vals).then((r) => setRes({ ...r, _for: slug }))
      .catch(() => setRes({ error: true })).finally(() => setBusy(false));
  };
  const reset = () => { setVals({}); setRes(null); };

  return (
    <>
      <div className="panel">
        <h3>What-If Policy Sandbox</h3>
        <div style={{ fontSize: 12, color: "#8b97b3", marginBottom: 10 }}>
          Move a lever, re-run the model with that driver knocked down, see the forecast change.
        </div>
        {LEVERS.map((l) => (
          <div key={l.key} style={{ marginBottom: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13 }}>
              <span>{l.label} <span style={{ color: "#64748b", fontSize: 11 }}>· {l.hint}</span></span>
              <span style={{ color: "#38bdf8" }}>{Math.round((vals[l.key] || 0) * 100)}%</span>
            </div>
            <input type="range" min="0" max="1" step="0.05" value={vals[l.key] || 0}
              onChange={(e) => setVals({ ...vals, [l.key]: parseFloat(e.target.value) })}
              style={{ width: "100%", accentColor: "#38bdf8" }} />
          </div>
        ))}
        <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
          <button className="btn" style={{ padding: "8px 18px", fontSize: 13 }} onClick={run} disabled={busy}>
            {busy ? "Running…" : "Run simulation"}
          </button>
          <button className="tab" onClick={reset} style={{ border: "1px solid #26304d" }}>Reset</button>
        </div>
      </div>

      {res && !res.error && res._for === slug && (
        <div className="panel">
          <h3>Forecast change · {slug}</h3>
          {["+1d", "+2d", "+3d"].map((k) => {
            const d = res.leads[k];
            return (
              <div className="stat" key={k}>
                <span>{k}</span>
                <span>
                  {d.baseline_pm25} → <b style={{ color: aqiColorFromValue(d.sim_aqi) }}>{d.sim_pm25}</b> µg/m³
                  &nbsp;(<span style={{ color: d.delta_pm25 <= 0 ? "#22c55e" : "#ef4444" }}>
                    {d.delta_pm25 > 0 ? "+" : ""}{d.delta_pm25}</span>)
                </span>
              </div>
            );
          })}
          <div style={{ fontSize: 11, color: "#8b97b3", marginTop: 8 }}>
            Feature-knockout counterfactual. Deltas are modest in clean seasons (meteorology dominates) and
            largest in winter burning episodes — an honest, physical result.
          </div>
        </div>
      )}
    </>
  );
}
