"use client";
import { useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { api, aqiColorFromValue, AQI_BANDS } from "../lib/api";
import ForecastChart from "../components/ForecastChart";
import Attribution from "../components/Attribution";
import Simulator from "../components/Simulator";
import Advisor from "../components/Advisor";
import Enforcement from "../components/Enforcement";
import SourcePanel from "../components/SourcePanel";
import Validation from "../components/Validation";

const AQIMap = dynamic(() => import("../components/AQIMap"), { ssr: false });
const TABS = ["Forecast", "Attribution", "Enforcement", "Simulator", "Advisor", "Validation"];

export default function Dashboard() {
  const [cities, setCities] = useState([]);
  const [geo, setGeo] = useState(null);
  const [wards, setWards] = useState(null);
  const [selected, setSelected] = useState("delhi");
  const [tab, setTab] = useState("Forecast");
  const [forecast, setForecast] = useState(null);
  const [history, setHistory] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [lead, setLead] = useState(1);
  const [err, setErr] = useState(null);
  const [layer, setLayer] = useState("city");   // city | wards | stations | grid
  const [stations, setStations] = useState(null);
  const [grid, setGrid] = useState(null);
  const [layerBusy, setLayerBusy] = useState(false);  // loading a detail layer
  const layerReqRef = useRef(0);                       // race guard for layer fetches
  const [stateFilter, setStateFilter] = useState("");
  const [search, setSearch] = useState("");
  // drill-down (sources + inspector route on the map)
  const [drill, setDrill] = useState(null);     // {bucket,label}
  const [sites, setSites] = useState(null);
  const [route, setRoute] = useState(null);
  const [drillBusy, setDrillBusy] = useState(false);
  // live data refresh
  const [fresh, setFresh] = useState(null);          // /freshness payload
  const [refreshing, setRefreshing] = useState(false);
  const [refreshMsg, setRefreshMsg] = useState(null);
  const [panelWide, setPanelWide] = useState(false); // expand tab panel over the map
  const pollRef = useRef(null);

  function loadCore() {
    api.cities().then((d) => { setCities(d.cities); setErr(null); }).catch((e) => setErr(String(e)));
    api.geoCities().then(setGeo).catch(() => {});
    api.metrics().then(setMetrics).catch(() => {});
    api.freshness().then(setFresh).catch(() => {});
  }
  useEffect(() => {
    loadCore();
    // if a refresh was already running (e.g. page reload mid-fetch), resume polling
    api.refreshStatus().then((s) => { if (s.running) startPolling(); }).catch(() => {});
    return () => pollRef.current && clearInterval(pollRef.current);
  }, []); // eslint-disable-line

  useEffect(() => {
    if (!selected) return;
    api.forecast(selected).then(setForecast).catch((e) => setErr(String(e)));
    api.history(selected, lead, 120).then(setHistory).catch(() => setHistory(null));
  }, [selected, lead]);

  // reset drill-down + wards when city or tab changes
  useEffect(() => { clearDrill(); }, [selected, tab]);

  // map layer: city dots (default) | ward | stations | 1-km grid.
  // A monotonic request id guards against races: if the user switches city or
  // layer while a fetch is in flight, the stale response is dropped instead of
  // overwriting the newer one (the #1 cause of "it showed the wrong city").
  useEffect(() => {
    setWards(null); setStations(null); setGrid(null);
    if (layer === "city") { setLayerBusy(false); return; }
    const reqId = ++layerReqRef.current;
    const fetcher = layer === "wards" ? api.geoWards
      : layer === "stations" ? api.geoStations : api.geoGrid;
    const setter = layer === "wards" ? setWards
      : layer === "stations" ? setStations : setGrid;
    setLayerBusy(true);
    fetcher(selected)
      .then((d) => { if (reqId === layerReqRef.current) setter(d || { type: "FeatureCollection", features: [], _none: true }); })
      .catch(() => { if (reqId === layerReqRef.current) setter({ type: "FeatureCollection", features: [], _none: true }); })
      .finally(() => { if (reqId === layerReqRef.current) setLayerBusy(false); });
  }, [layer, selected]);

  // hide the all-India city dots only when a detail layer actually rendered
  // something — so an empty/failed detail layer never leaves a blank map.
  const detailCount = layer === "stations" ? stations?.features?.length
    : layer === "grid" ? grid?.features?.length
    : layer === "wards" ? wards?.features?.length : 0;
  const hideCities = layer !== "city" && detailCount > 0;

  function clearDrill() { setDrill(null); setSites(null); setRoute(null); }

  function drillInto(bucket, label) {
    setDrill({ bucket, label }); setRoute(null); setSites(null); setDrillBusy(true);
    api.sources(selected, bucket)
      .then((d) => setSites(d))
      .catch(() => setSites({ error: "The source lookup timed out (OpenStreetMap can be slow). Retry usually succeeds — the result is then cached.", retryable: true }))
      .finally(() => setDrillBusy(false));
  }
  function drawRoute() {
    if (!drill) return;
    api.route(selected, drill.bucket).then(setRoute).catch(() => {});
  }

  // ---- live fetch ----------------------------------------------------------
  function startPolling() {
    setRefreshing(true);
    setRefreshMsg("fetching weather + CAMS + CPCB + fires…");
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      try {
        const s = await api.refreshStatus();
        if (s.running) {
          // surface the pipeline's own last log line as progress
          const lines = (s.log_tail || "").trim().split("\n");
          setRefreshMsg(lines[lines.length - 1]?.slice(0, 90) || "working…");
        } else {
          clearInterval(pollRef.current); pollRef.current = null;
          setRefreshing(false);
          setRefreshMsg(s.ok ? "✓ data refreshed" : "⚠ refresh failed — see outputs/live_update_api.log");
          if (s.ok) { loadCore(); api.forecast(selected).then(setForecast).catch(() => {}); }
          setTimeout(() => setRefreshMsg(null), 8000);
        }
      } catch { /* backend briefly busy — keep polling */ }
    }, 4000);
  }

  async function liveFetch(scope) {
    if (refreshing) return;
    try {
      // "city" = fast (~1-3 min): fetch only the selected city, rebuild, re-predict.
      // "all"  = full (~10-20 min): all 121 cities.
      const r = await api.refresh(scope === "city" ? selected : undefined);
      if (r.started === false) { setRefreshMsg("a refresh is already running"); startPolling(); return; }
      startPolling();
    } catch (e) {
      setRefreshMsg(`could not start refresh: ${String(e).slice(0, 60)}`);
      setTimeout(() => setRefreshMsg(null), 6000);
    }
  }

  // map markers derived from drill sites (numbered when a route is drawn)
  const mapSites = (sites && sites.sites)
    ? sites.sites.map((s) => {
        let order = 0;
        if (route && route.stops) {
          const i = route.stops.findIndex((st) => st.lat === s.lat && st.lon === s.lon);
          order = i >= 0 ? i + 1 : 0;
        }
        return { ...s, order };
      })
    : null;

  const sel = cities.find((c) => c.city_slug === selected);
  const visibleCities = cities
    .filter((c) => !stateFilter || c.state === stateFilter)
    .filter((c) => !search || c.city.toLowerCase().includes(search.toLowerCase()));

  return (
    <div className="dash">
      <div className="topbar">
        <Link href="/" className="logo">◦ VAYU-Drishti</Link>

        {/* data freshness + one-click live fetch */}
        <span className="chip" title={fresh ? `feature table last date: ${fresh.table_last_date}` : ""}>
          <span className={`pulse ${fresh && !fresh.is_live ? "stale" : ""}`} />
          {fresh ? (fresh.is_live ? `live · ${fresh.table_last_date}` : `data ${fresh.age_days}d old`) : "…"}
        </span>
        <button className="btn-sm btn-primary" disabled={refreshing}
          title="Fetch fresh weather, CAMS, CPCB observations and fires for the selected city, rebuild features and re-predict (~1-3 min)"
          onClick={() => liveFetch("city")}>
          {refreshing ? <span className="spin">⟳</span> : "⟳"} Live fetch
        </button>
        <button className="btn-sm" disabled={refreshing}
          title="Full refresh of all 121 cities (~10-20 min)"
          onClick={() => liveFetch("all")}>
          all cities
        </button>
        {refreshMsg && <span style={{ fontSize: 11, color: "#8b97b3", maxWidth: 340,
          overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{refreshMsg}</span>}

        <div className="tabs">
          {TABS.map((t) => (
            <button key={t} className={`tab ${tab === t ? "active" : ""}`} onClick={() => setTab(t)}>{t}</button>
          ))}
        </div>
      </div>

      {/* sidebar: state -> city selectors + league table */}
      <div className="sidebar">
        <h3 style={{ color: "#8b97b3", fontSize: 12, letterSpacing: 1, margin: "6px 4px 8px" }}>
          SELECT LOCATION
        </h3>
        <input className="search" placeholder="🔍 Search city…" value={search}
          onChange={(e) => setSearch(e.target.value)} />
        <select value={stateFilter} onChange={(e) => setStateFilter(e.target.value)}
          style={{ width: "100%", padding: "8px 10px", marginBottom: 6, borderRadius: 8,
            background: "var(--panel2)", color: "var(--text)", border: "1px solid var(--border)" }}>
          <option value="">All states ({new Set(cities.map((c) => c.state)).size})</option>
          {[...new Set(cities.map((c) => c.state))].sort().map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <div style={{ fontSize: 11, color: "#64748b", margin: "0 4px 8px" }}>
          Station / ward level: use the map layer buttons (top-left of the map).
        </div>
        <h3 style={{ color: "#8b97b3", fontSize: 12, letterSpacing: 1, margin: "6px 4px 10px" }}>
          {stateFilter || "ALL INDIA"} · worst first · {visibleCities.length} cities
        </h3>
        {err && <div className="loading">⚠ {err}<br />Is the API up on :8000?</div>}
        {visibleCities.map((c) => (
          <div key={c.city_slug}
               className={`city-row ${c.city_slug === selected ? "active" : ""}`}
               onClick={() => setSelected(c.city_slug)}>
            <span className="dot" style={{ background: aqiColorFromValue(c.latest_aqi) }} />
            <div>
              <div className="city-name">{c.city}</div>
              <div className="city-sub">{c.state}</div>
            </div>
            <span className="aqi-badge" style={{ color: aqiColorFromValue(c.latest_aqi) }}>
              {c.latest_aqi != null ? Math.round(c.latest_aqi) : "—"}
            </span>
          </div>
        ))}
      </div>

      {/* main: map + overlay panel (content switches by tab) */}
      <div className="main">
        <AQIMap geojson={geo} wards={wards} stations={stations} grid={grid} sites={mapSites} route={route}
                onSelect={setSelected} selected={selected} layer={layer} hideCities={hideCities} />

        <div style={{ position: "absolute", top: 12, left: 12, zIndex: 5, background: "var(--panel)",
          border: "1px solid var(--border)", borderRadius: 8, padding: 4, fontSize: 12,
          display: "flex", gap: 2, alignItems: "center" }}>
          {[["city", "All cities"], ["stations", "Stations"], ["grid", "1-km grid"], ["wards", "Wards"]].map(([k, l]) => (
            <button key={k} onClick={() => setLayer(k)} className="tab"
              style={{ padding: "5px 10px",
                color: layer === k ? "#38bdf8" : "#8b97b3",
                background: layer === k ? "var(--panel2)" : "transparent",
                border: layer === k ? "1px solid #38bdf8" : "1px solid transparent" }}>{l}</button>
          ))}
          {/* single, always-consistent status readout for the active detail layer */}
          {layer !== "city" && (
            <span style={{ alignSelf: "center", padding: "0 8px", whiteSpace: "nowrap",
              color: layerBusy ? "#8b97b3" : detailCount > 0 ? "#38bdf8" : "#eab308" }}>
              {layerBusy ? <><span className="spin">⟳</span> loading {sel ? sel.city : selected}…</>
                : detailCount > 0
                  ? `${detailCount} ${layer === "stations" ? "stations" : layer === "grid" ? "grid cells" : (wards?.unit_label || "wards")}`
                  : layer === "wards" ? "no ward map for this city"
                  : layer === "stations" ? "no monitoring stations here"
                  : "no grid available here"}
            </span>
          )}
        </div>

        {/* legend — CPCB absolute for the national view; relative ramp for the
            intra-city detail layers (with the actual range) */}
        <div className="map-legend">
          {layer !== "city" && detailCount > 0 ? (
            <>
              <div style={{ color: "#8b97b3", marginBottom: 4, letterSpacing: .5, textTransform: "capitalize" }}>
                {layer === "grid" ? "1-km grid" : layer === "wards" ? (wards?.unit_label || "wards") : "stations"} · relative
              </div>
              <div style={{ height: 10, borderRadius: 5, marginBottom: 4,
                background: "linear-gradient(90deg,#16a34a,#84cc16,#eab308,#f97316,#ef4444)" }} />
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#8b97b3" }}>
                <span>cleaner</span><span>dirtier (within city)</span>
              </div>
              <div style={{ fontSize: 10, color: "#64748b", marginTop: 4 }}>
                shading stretched to this city&apos;s range — click any {layer === "stations" ? "dot" : "area"} for the real AQI
              </div>
            </>
          ) : (
            <>
              <div style={{ color: "#8b97b3", marginBottom: 4, letterSpacing: .5 }}>CPCB AQI</div>
              {AQI_BANDS.map((b, i) => (
                <div className="row" key={b.label}>
                  <span className="sw" style={{ background: b.color }} />
                  <span>{b.label} {i < AQI_BANDS.length - 1 ? `≤ ${b.max}` : "> 400"}</span>
                </div>
              ))}
            </>
          )}
          {mapSites && mapSites.length > 0 && (
            <div className="row" style={{ marginTop: 4, paddingTop: 4, borderTop: "1px solid var(--border)" }}>
              <span className="sw" style={{ background: "#f97316", borderRadius: "50%" }} />
              <span>emitter site ({drill?.label})</span>
            </div>
          )}
        </div>

        <div className={`overlay-panel ${panelWide ? "wide" : ""}`}>
          <button className="panel-expand" onClick={() => setPanelWide(!panelWide)}
            title={panelWide ? "shrink panel back" : "expand this tab over the window"}>
            {panelWide ? "⇥ shrink" : "⛶ expand"}
          </button>
          <div style={{ margin: "12px 12px 0", fontSize: panelWide ? 18 : 15, fontWeight: 700 }}>
            {sel ? `${sel.city}, ${sel.state}` : selected}
          </div>
          {forecast && !forecast.is_live && (
            <div style={{ margin: "6px 12px 0", fontSize: 11, color: "#eab308",
              background: "rgba(234,179,8,.1)", border: "1px solid rgba(234,179,8,.3)",
              borderRadius: 6, padding: "4px 8px", display: "flex", alignItems: "center", gap: 8 }}>
              <span>⚠ forecast issued {forecast.data_age_days}d ago</span>
              <button className="btn-sm" style={{ padding: "2px 8px", fontSize: 11 }}
                disabled={refreshing} onClick={() => liveFetch("city")}>
                {refreshing ? "fetching…" : "⟳ fetch now"}
              </button>
            </div>
          )}

          {/* drill-down panel shows on any tab once a source is clicked */}
          {drill && (
            <SourcePanel bucket={drill.bucket} label={drill.label} data={sites}
              route={route} busy={drillBusy} onRoute={drawRoute} onClear={clearDrill}
              onRetry={() => drillInto(drill.bucket, drill.label)} />
          )}

          {tab === "Forecast" && (
            <>
              <div className="panel">
                <h3>72-hour Forecast{forecast?.issue_label ? ` · issued ${forecast.issue_label}` : ""}</h3>
                {!forecast ? <div className="loading">loading…</div> : (
                  <div className="cards">
                    {["+1d", "+2d", "+3d"].map((k) => {
                      const f = forecast.leads[k];
                      return (
                        <div className="card" key={k}>
                          <div className="lead">{f.target_label || k}</div>
                          <div className="val" style={{ color: aqiColorFromValue(f.aqi) }}>{f.pm25}</div>
                          <div className="band">{f.pm25_p10}–{f.pm25_p90} µg/m³</div>
                          <div className="cat" style={{ color: aqiColorFromValue(f.aqi) }}>{f.aqi_category}</div>
                        </div>
                      );
                    })}
                  </div>
                )}
                {forecast?.observed_pm25_today != null && (
                  <div style={{ fontSize: 12, color: "#8b97b3", marginTop: 10 }}>
                    Observed on issue day: {forecast.observed_pm25_today} µg/m³
                  </div>
                )}
              </div>

              <div className="panel">
                <h3>Prediction vs Ground Truth
                  <span style={{ float: "right" }}>
                    {[1, 2, 3].map((l) => (
                      <button key={l} onClick={() => setLead(l)} className="tab"
                        style={{ padding: "2px 8px", marginLeft: 4,
                          color: lead === l ? "#38bdf8" : "#8b97b3",
                          border: lead === l ? "1px solid #38bdf8" : "1px solid transparent" }}>+{l}d</button>
                    ))}
                  </span>
                </h3>
                {!history ? <div className="loading">loading…</div> : (
                  <>
                    <ForecastChart series={history.series} />
                    <div className="stat"><span>Backtest MAE (+{lead}d)</span>
                      <span>{history.mae_ugm3} µg/m³ · {history.n_matched} matched days</span></div>
                  </>
                )}
              </div>

              {metrics && (
                <div className="panel">
                  <h3>Model accuracy (untouched 2026 test)</h3>
                  {[1, 2, 3].map((l) => {
                    const p = metrics.leads[`t${l}`].point;
                    const cat = metrics.leads[`t${l}`].category;
                    return (
                      <div className="stat" key={l}>
                        <span>+{l}d</span>
                        <span>R² {p.r2.toFixed(2)} · skill {p.skill_vs_persistence >= 0 ? "+" : ""}
                          {p.skill_vs_persistence.toFixed(2)} · cat±1 {(cat.within1_acc * 100).toFixed(0)}%</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </>
          )}

          {tab === "Attribution" && <Attribution slug={selected} onDrill={drillInto} />}
          {tab === "Enforcement" && <Enforcement slug={selected} onDrill={drillInto} />}
          {tab === "Simulator" && <Simulator slug={selected} />}
          {tab === "Advisor" && <Advisor slug={selected} />}
          {tab === "Validation" && <Validation slug={selected} />}
        </div>
      </div>
    </div>
  );
}
