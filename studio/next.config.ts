import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Separate build folders let several builds run side by side (NEXT_DIST_DIR=.next-x).
  distDir: process.env.NEXT_DIST_DIR || ".next",
  // A self-contained server for the Docker image (deploy/studio.Dockerfile).
  output: "standalone",
  // Tailwind 4 runs as a Turbopack loader on CSS files.
  turbopack: {
    rules: { "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" } },
  },
};

export default nextConfig;
