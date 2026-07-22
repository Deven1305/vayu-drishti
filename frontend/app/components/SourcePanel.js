"use client";
// Drill-down: shows the real emitter sites for a clicked source bucket, with a
// button to draw the inspector route. Sites/route are lifted to the dashboard
// so they render on the shared map. Every site links to its evidence page
// (OpenStreetMap element / NASA FIRMS fire map) — same link as the map popup.
export default function SourcePanel({ bucket, label, data, route, onRoute, onClear, onRetry, busy }) {
  return (
    <div className="panel" style={{ borderColor: "#38bdf8" }}>
      <h3>
        Sources · {label || bucket}
        <button className="tab" onClick={onClear}
          style={{ float: "right", border: "1px solid #26304d", padding: "2px 8px" }}>✕ close</button>
      </h3>
      {busy ? <div className="loading">finding real sites…</div> : !data ? null :
        data.error ? (
          <div style={{ fontSize: 12, color: "#eab308", lineHeight: 1.5 }}>
            {data.error}
            {onRetry && (
              <div style={{ marginTop: 8 }}>
                <button className="btn-sm" onClick={onRetry}>↻ Retry lookup</button>
              </div>
            )}
          </div>
        ) : data.count === 0 ? (
          <div style={{ fontSize: 12, color: "#8b97b3", lineHeight: 1.5 }}>
            {data.note || "No point sites for this source (it may be diffuse, e.g. traffic)."}
          </div>
        ) : (
          <>
            <div style={{ fontSize: 12, color: "#8b97b3", marginBottom: 8 }}>
              {data.count} real sites · data: <b style={{ color: "#e6ebf5" }}>{data.source}</b>
              <br />shown as orange dots on the map — click a dot or a name for details
            </div>
            <div style={{ maxHeight: 220, overflowY: "auto" }}>
              {data.sites.map((s, i) => (
                <div key={i} className="stat">
                  <span style={{ minWidth: 0 }}>
                    {route ? <b style={{ color: "#38bdf8" }}>#{i + 1} </b> : ""}
                    {s.url ? (
                      <a href={s.url} target="_blank" rel="noreferrer"
                         title={`open on ${s.url_label || "source"}`}
                         style={{ color: "#e6ebf5", textDecoration: "underline",
                                  textDecorationColor: "#38bdf8" }}>
                        {s.name} ↗
                      </a>
                    ) : s.name}
                  </span>
                  <span style={{ color: "#8b97b3", whiteSpace: "nowrap" }}>{s.dist_km} km</span>
                </div>
              ))}
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 10, alignItems: "center" }}>
              <button className="btn-sm btn-primary" onClick={onRoute}>
                🚓 Inspector route
              </button>
              {route && route.n_stops > 0 && (
                <span style={{ fontSize: 12, color: "#38bdf8" }}>
                  {route.n_stops} stops · {route.total_km} km
                </span>
              )}
            </div>
            <div style={{ fontSize: 10.5, color: "#64748b", marginTop: 8, lineHeight: 1.5 }}>
              Provenance: each link opens the authoritative record —{" "}
              {String(data.source || "").includes("FIRMS")
                ? "the NASA FIRMS fire map centred on that detection."
                : "the OpenStreetMap element page (id, tags, edit history)."}
            </div>
          </>
        )}
    </div>
  );
}
