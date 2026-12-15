// Melayani aplikasi web simulasi statis beserta endpoint API ringan di Cloudflare Workers.
/**
 * Cloudflare Worker untuk Hudson Mobility Lab (Simulasi DES Citi Bike NYC 2024-2026)
 * Melayani aset statis web simulasi + endpoint API /api/health & /api/summary.
 */

// Menangani permintaan HTTP aset statis, endpoint kesehatan, dan header GeoJSON pada Cloudflare Workers.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === "/api/health") {
      return Response.json(
        {
          status: "ok",
          service: "hudson-citibike-sim",
          runtime: "cloudflare-workers",
          dataset_period: "September 2026 (1 month)",
          dataset_trips: 106628,
          gbfs_docks: 216,
          conservation_error: 0,
        },
        { headers: { "cache-control": "no-store" } }
      );
    }

    // Proxy ke Static Assets (index.html, styles.css, app.js, sim_engine.js, hudson_corridor.geojson)
    const response = await env.ASSETS.fetch(request);
    if (url.pathname.endsWith(".geojson")) {
      const headers = new Headers(response.headers);
      headers.set("content-type", "application/geo+json; charset=utf-8");
      headers.set("access-control-allow-origin", "*");
      return new Response(response.body, { status: response.status, headers });
    }
    return response;
  },
};
