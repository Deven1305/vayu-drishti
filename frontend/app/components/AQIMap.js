"use client";
import { useEffect, useRef } from "react";
import maplibregl from "maplibre-gl";
import { aqiColorFromValue, aqiTextOn, AQI_BANDS } from "../lib/api";

// ---- popup builders -------------------------------------------------------
// All colors are INLINE so no stylesheet-order accident (maplibre's white
// default vs our dark theme) can ever make the text unreadable again.
const esc = (s) => String(s ?? "").replace(/[&<>"]/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function aqiPopupHTML({ title, subtitle, aqi, category, pm25 }) {
  const band = aqiColorFromValue(aqi);
  const txt = aqiTextOn(band);
  if (!category && aqi != null)
    category = (AQI_BANDS.find((b) => aqi <= b.max) || {}).label;
  return `
  <div style="font:12px/1.45 system-ui,sans-serif;color:#e6ebf5;min-width:190px">
    <div style="font-weight:700;font-size:13px;margin-bottom:2px">${esc(title)}</div>
    ${subtitle ? `<div style="color:#8b97b3;font-size:11px;margin-bottom:6px">${esc(subtitle)}</div>` : ""}
    <div style="display:flex;align-items:center;gap:8px;margin:6px 0">
      <span style="background:${band};color:${txt};font-weight:800;font-size:15px;
        padding:3px 10px;border-radius:8px">${aqi != null ? Math.round(aqi) : "—"}</span>
      <span style="font-weight:700;color:${band === "#7f1d1d" ? "#f87171" : band}">${esc(category || "")}</span>
    </div>
    ${pm25 != null ? `<div style="color:#8b97b3">PM2.5 <b style="color:#e6ebf5">${Number(pm25).toFixed(0)} µg/m³</b></div>` : ""}
  </div>`;
}

function sitePopupHTML(p) {
  const link = p.url
    ? `<a href="${esc(p.url)}" target="_blank" rel="noreferrer"
         style="color:#38bdf8;text-decoration:underline">${esc(p.url_label || "open source page")} ↗</a>`
    : "";
  return `
  <div style="font:12px/1.5 system-ui,sans-serif;color:#e6ebf5;min-width:180px">
    <div style="font-weight:700;font-size:13px;margin-bottom:4px">${esc(p.name)}</div>
    <div style="color:#8b97b3">${esc(String(p.type || "").replace(/_/g, " "))} · ${esc(p.dist_km)} km from centre</div>
    ${p.date ? `<div style="color:#8b97b3">detected ${esc(p.date)}</div>` : ""}
    ${p.order ? `<div style="color:#38bdf8;font-weight:700">route stop #${esc(p.order)}</div>` : ""}
    ${link ? `<div style="margin-top:6px">${link}</div>` : ""}
  </div>`;
}

const POPUP_OPTS = { maxWidth: "280px", closeButton: true };

// Continuous "relative" colour ramp for INTRA-CITY layers (grid/wards/stations):
// stretches green→yellow→red across the actual [lo,hi] AQI of what's on screen,
// so real within-city differences show even when every value sits in one CPCB
// band (e.g. a clean city where all cells are 13–65 = all "green" on the
// absolute scale). The all-India view keeps the absolute CPCB step colours.
function relRamp(domain, prop = "aqi") {
  let lo = domain && domain[0] != null ? domain[0] : 0;
  let hi = domain && domain[1] != null ? domain[1] : lo + 1;
  if (hi - lo < 4) hi = lo + 4;                    // avoid a degenerate ramp
  const q = (t) => lo + (hi - lo) * t;
  return ["interpolate", ["linear"], ["coalesce", ["get", prop], lo],
    q(0), "#16a34a", q(0.35), "#84cc16", q(0.55), "#eab308",
    q(0.75), "#f97316", q(1), "#ef4444"];
}
// derive [min,max] AQI from a FeatureCollection when the API didn't send one
function domainOf(fc) {
  if (fc && fc._aqi_domain && fc._aqi_domain[0] != null) return fc._aqi_domain;
  const vs = (fc?.features || []).map((f) => f.properties?.aqi).filter((v) => v != null);
  return vs.length ? [Math.min(...vs), Math.max(...vs)] : [0, 100];
}

// MapLibre map of India with one circle per city, colored by latest AQI.
// (This is the deck.gl HexagonLayer's job done with a native MapLibre circle
// layer — same visual, far fewer deps; deck.gl overlay is a drop-in later.)
const INDIA_BOUNDS = [[68, 7], [98, 37]];   // the default all-cities view

export default function AQIMap({ geojson, wards, stations, grid, sites, route, onSelect, selected,
                                 layer = "city", hideCities = false }) {
  const ref = useRef(null);
  const mapRef = useRef(null);
  const prevLayerRef = useRef("city");

  useEffect(() => {
    if (mapRef.current) return;
    const map = new maplibregl.Map({
      container: ref.current,
      style: {
        version: 8,
        // free glyph server (no key) so the ward-label symbol layer can render text
        glyphs: "https://fonts.openmaptiles.org/{fontstack}/{range}.pbf",
        sources: {
          carto: {
            type: "raster",
            // "voyager" = a normal, readable basemap (not the heavy dark one)
            tiles: ["https://a.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png"],
            tileSize: 256, attribution: "© OpenStreetMap © CARTO",
          },
        },
        layers: [{ id: "carto", type: "raster", source: "carto" }],
      },
      center: [80, 23], zoom: 3.9,
    });
    map.addControl(new maplibregl.NavigationControl(), "bottom-right");
    mapRef.current = map;

    map.on("load", () => {
      map.addSource("cities", { type: "geojson", data: geojson || { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "city-dots", type: "circle", source: "cities",
        paint: {
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, 5, 8, 12],
          "circle-color": [
            "step", ["coalesce", ["get", "aqi"], 0],
            "#22c55e", 51, "#84cc16", 101, "#eab308", 201, "#f97316", 301, "#ef4444", 401, "#7f1d1d",
          ],
          "circle-stroke-width": 1.5, "circle-stroke-color": "#0a0e1a", "circle-opacity": 0.9,
        },
      });
      map.on("click", "city-dots", (e) => {
        const p = e.features[0].properties;
        onSelect && onSelect(p.city_slug);
        new maplibregl.Popup(POPUP_OPTS).setLngLat(e.lngLat)
          .setHTML(aqiPopupHTML({ title: p.city, subtitle: p.state,
            aqi: p.aqi, category: p.aqi_category, pm25: p.pm25 }))
          .addTo(map);
      });
      map.on("mouseenter", "city-dots", () => (map.getCanvas().style.cursor = "pointer"));
      map.on("mouseleave", "city-dots", () => (map.getCanvas().style.cursor = ""));

      // ward choropleth (empty until a city's wards are loaded). Colour is a
      // relative ramp set per-city in the wards effect (see relRamp).
      map.addSource("wards", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "ward-fill", type: "fill", source: "wards",
        paint: { "fill-color": "#84cc16", "fill-opacity": 0.55 },
      });
      map.addLayer({
        id: "ward-line", type: "line", source: "wards",
        paint: { "line-color": "#0a0e1a", "line-width": 0.5, "line-opacity": 0.35 },
      });
      // ward name/number labels — collision-managed, appear as you zoom in
      map.addLayer({
        id: "ward-label", type: "symbol", source: "wards", minzoom: 10.5,
        layout: {
          "text-field": ["coalesce", ["get", "ward"], ["get", "name"], ""],
          "text-size": ["interpolate", ["linear"], ["zoom"], 10.5, 9, 15, 13],
          "text-font": ["Open Sans Semibold", "Noto Sans Bold"],
          "text-allow-overlap": false, "text-padding": 3, "symbol-avoid-edges": true,
        },
        paint: { "text-color": "#0a0e1a", "text-halo-color": "#ffffff",
                 "text-halo-width": 1.4 },
      });
      map.on("click", "ward-fill", (e) => {
        const p = e.features[0].properties;
        new maplibregl.Popup(POPUP_OPTS).setLngLat(e.lngLat)
          .setHTML(aqiPopupHTML({ title: p.ward || "Area",
            subtitle: "IDW of stations · level-matched to +1d forecast",
            aqi: p.aqi, category: p.aqi_category, pm25: p.pm25 }))
          .addTo(map);
      });
      map.on("mouseenter", "ward-fill", () => (map.getCanvas().style.cursor = "pointer"));
      map.on("mouseleave", "ward-fill", () => (map.getCanvas().style.cursor = ""));

      // ~1-km grid surface (IDW of stations, level-matched to forecast)
      map.addSource("grid", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "grid-fill", type: "fill", source: "grid",
        paint: { "fill-color": "#84cc16", "fill-opacity": 0.5 },  // ramp set per-city
      });
      map.on("click", "grid-fill", (e) => {
        const p = e.features[0].properties;
        new maplibregl.Popup(POPUP_OPTS).setLngLat(e.lngLat)
          .setHTML(aqiPopupHTML({ title: "≈1-km grid cell",
            subtitle: "IDW of stations, level-matched to +1d forecast",
            aqi: p.aqi, category: p.aqi_category, pm25: p.pm25 }))
          .addTo(map);
      });

      // station points (real intra-city distribution)
      map.addSource("stations", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "station-dots", type: "circle", source: "stations",
        paint: {
          "circle-radius": 9,
          "circle-color": "#84cc16",          // relative ramp set per-city
          "circle-stroke-width": 2.5, "circle-stroke-color": "#0a0e1a",
        },
      });
      map.on("click", "station-dots", (e) => {
        const p = e.features[0].properties;
        new maplibregl.Popup(POPUP_OPTS).setLngLat(e.lngLat)
          .setHTML(aqiPopupHTML({ title: p.station,
            subtitle: "monitoring station · 21-day median",
            aqi: p.aqi, category: p.aqi_category, pm25: p.pm25 }))
          .addTo(map);
      });
      map.on("mouseenter", "station-dots", () => (map.getCanvas().style.cursor = "pointer"));
      map.on("mouseleave", "station-dots", () => (map.getCanvas().style.cursor = ""));

      // inspector route (line) + source sites (markers)
      map.addSource("route", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "route-line", type: "line", source: "route",
        paint: { "line-color": "#38bdf8", "line-width": 3, "line-dasharray": [2, 1] },
      });
      map.addSource("sites", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "site-dots", type: "circle", source: "sites",
        paint: {
          "circle-radius": 7, "circle-color": "#f97316",
          "circle-stroke-width": 2, "circle-stroke-color": "#fff",
        },
      });
      map.on("click", "site-dots", (e) => {
        const p = e.features[0].properties;
        new maplibregl.Popup(POPUP_OPTS).setLngLat(e.lngLat)
          .setHTML(sitePopupHTML(p)).addTo(map);
      });
      map.on("mouseenter", "site-dots", () => (map.getCanvas().style.cursor = "pointer"));
      map.on("mouseleave", "site-dots", () => (map.getCanvas().style.cursor = ""));
    });
    return () => { map.remove(); mapRef.current = null; };
  }, []); // eslint-disable-line

  // update city dots when geojson changes
  useEffect(() => {
    const map = mapRef.current;
    if (map && map.getSource("cities") && geojson) map.getSource("cities").setData(geojson);
  }, [geojson]);

  // layer visibility + camera: hide the all-India dots while a detail layer is
  // showing, and zoom back out to India the moment we return to "All cities".
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const apply = () => {
      if (!map.getLayer || !map.getLayer("city-dots")) return false;
      map.setLayoutProperty("city-dots", "visibility", hideCities ? "none" : "visible");
      if (layer === "city" && prevLayerRef.current !== "city") {
        map.fitBounds(INDIA_BOUNDS, { padding: 20, duration: 700 });
      }
      prevLayerRef.current = layer;
      return true;
    };
    if (!apply()) map.once("load", apply);   // retry once the layers are added
  }, [layer, hideCities]);

  // ward overlay + fly-to when wards change
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getSource("wards")) return;
    const fc = wards && wards.features ? wards : { type: "FeatureCollection", features: [] };
    map.getSource("wards").setData(fc);
    if (fc.features.length) {
      map.setPaintProperty("ward-fill", "fill-color", relRamp(domainOf(fc)));
      // fit to ward bbox
      const b = new maplibregl.LngLatBounds();
      fc.features.forEach((f) => {
        const geom = f.geometry; if (!geom) return;
        const coords = geom.type === "Polygon" ? geom.coordinates.flat()
          : geom.type === "MultiPolygon" ? geom.coordinates.flat(2) : [];
        coords.forEach((c) => Array.isArray(c) && c.length >= 2 && b.extend(c));
      });
      if (!b.isEmpty()) map.fitBounds(b, { padding: 60, maxZoom: 11, duration: 800 });
    }
  }, [wards]);

  // 1-km grid surface
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getSource("grid")) return;
    const fc = grid && grid.features ? grid : { type: "FeatureCollection", features: [] };
    map.getSource("grid").setData(fc);
    if (fc.features.length) {
      map.setPaintProperty("grid-fill", "fill-color", relRamp(domainOf(fc)));
      const b = new maplibregl.LngLatBounds();
      fc.features.forEach((f) => {
        const g = f.geometry;
        if (g && g.type === "Polygon") g.coordinates[0].forEach((c) => b.extend(c));
      });
      if (!b.isEmpty()) map.fitBounds(b, { padding: 40, maxZoom: 11, duration: 800 });
    }
  }, [grid]);

  // station points
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getSource("stations")) return;
    const fc = stations && stations.features ? stations : { type: "FeatureCollection", features: [] };
    map.getSource("stations").setData(fc);
    if (fc.features.length) {
      map.setPaintProperty("station-dots", "circle-color", relRamp(domainOf(fc)));
      const b = new maplibregl.LngLatBounds();
      fc.features.forEach((f) => b.extend(f.geometry.coordinates));
      if (!b.isEmpty()) map.fitBounds(b, { padding: 80, maxZoom: 12, duration: 800 });
    }
  }, [stations]);

  // source markers
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getSource("sites")) return;
    const feats = (sites || []).map((s, i) => ({
      type: "Feature", geometry: { type: "Point", coordinates: [s.lon, s.lat] },
      properties: { name: s.name, type: s.type, dist_km: s.dist_km, order: s.order || 0,
        url: s.url || "", url_label: s.url_label || "", date: s.date || "" },
    }));
    map.getSource("sites").setData({ type: "FeatureCollection", features: feats });
    if (feats.length) {
      const b = new maplibregl.LngLatBounds();
      feats.forEach((f) => b.extend(f.geometry.coordinates));
      if (!b.isEmpty()) map.fitBounds(b, { padding: 80, maxZoom: 12, duration: 800 });
    }
  }, [sites]);

  // inspector route line
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.getSource("route")) return;
    if (!route || !route.stops || !route.stops.length) {
      map.getSource("route").setData({ type: "FeatureCollection", features: [] });
      return;
    }
    const coords = [[route.start.lon, route.start.lat],
      ...route.stops.map((s) => [s.lon, s.lat])];
    map.getSource("route").setData({
      type: "Feature", geometry: { type: "LineString", coordinates: coords }, properties: {},
    });
  }, [route]);

  return <div ref={ref} style={{ position: "absolute", inset: 0 }} />;
}
