"use client";
import dynamic from "next/dynamic";
import Link from "next/link";

// Three.js must be client-only (no SSR)
const Globe = dynamic(() => import("./components/Globe"), { ssr: false });

// real numbers from the trained system (outputs/test_report.json + features.yaml)
const STATS = [
  ["121", "cities forecast"],
  ["72 h", "forecast horizon"],
  ["+16%", "skill vs persistence"],
  ["99%", "AQI category ±1"],
];

export default function Landing() {
  return (
    <div className="landing">
      <div className="landing-canvas"><Globe /></div>
      <div className="landing-overlay">
        <div className="signal">◦ SIGNAL &nbsp;→&nbsp; ACTION ◦</div>
        <h1 className="brand">VAYU-Drishti</h1>
        <p className="tagline">
          The intelligence layer India&apos;s air-quality network never got —
          72-hour ward-level AQI forecasts, source attribution, and citizen
          advisories. Cutting signal-to-intervention time from days to minutes.
        </p>
        <div className="stat-row">
          {STATS.map(([v, l]) => (
            <div className="stat-chip" key={l}>
              <div className="v">{v}</div>
              <div className="l">{l}</div>
            </div>
          ))}
        </div>
        <Link href="/dashboard"><button className="btn">Enter Dashboard →</button></Link>
        <div className="foot">
          Satellite · CPCB ground truth · ERA5/CAMS meteorology · NASA FIRMS fires
        </div>
      </div>
    </div>
  );
}
