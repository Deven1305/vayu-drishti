// maplibre's stylesheet MUST come first so our globals.css (dark popup theme)
// wins the cascade — reversed order gave white popups with light grey text.
import "maplibre-gl/dist/maplibre-gl.css";
import "./globals.css";

export const metadata = {
  title: "VAYU-Drishti — AI Air Quality Intelligence",
  description: "72-hour ward-level AQI forecasts, source attribution, and citizen advisories for India.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
