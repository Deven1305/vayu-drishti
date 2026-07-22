/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // let the browser call the FastAPI backend directly during dev
  async rewrites() {
    return [
      { source: "/api/:path*", destination: (process.env.API_BASE || "http://127.0.0.1:8000") + "/:path*" },
    ];
  },
};
module.exports = nextConfig;
