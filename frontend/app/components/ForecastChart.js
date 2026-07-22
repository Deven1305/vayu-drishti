"use client";
import {
  ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer,
} from "recharts";

// The prediction-vs-ground-truth overlay chart.
// - shaded band = 80% prediction interval (p10..p90)
// - blue line   = model forecast (p50)
// - white line  = actual observed PM2.5 (ground truth)
export default function ForecastChart({ series }) {
  const data = (series || []).map((d) => ({
    date: String(d.target_date).slice(5),   // MM-DD
    pred: d.pred, actual: d.actual,
    band: d.pred_hi != null && d.pred_lo != null ? [d.pred_lo, d.pred_hi] : null,
  }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: -18 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#26304d" />
        <XAxis dataKey="date" tick={{ fill: "#8b97b3", fontSize: 10 }} minTickGap={24} />
        <YAxis tick={{ fill: "#8b97b3", fontSize: 10 }} />
        <Tooltip contentStyle={{ background: "#1a2138", border: "1px solid #26304d", borderRadius: 8, color: "#e6ebf5" }} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Area type="monotone" dataKey="band" stroke="none" fill="#38bdf8" fillOpacity={0.15} name="80% interval" />
        <Line type="monotone" dataKey="pred" stroke="#38bdf8" dot={false} strokeWidth={2} name="Forecast (model)" />
        <Line type="monotone" dataKey="actual" stroke="#e6ebf5" dot={false} strokeWidth={1.6} name="Actual (ground truth)" />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
