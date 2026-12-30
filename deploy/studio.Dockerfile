# syntax=docker/dockerfile:1
# Polis Studio web app (Next.js, standalone output). Build from the repo root:
#   docker build -f deploy/studio.Dockerfile -t polis-studio .
# The app needs no build-time settings: the backend address and token are
# entered in the setup wizard and kept in the browser.

FROM node:22-bookworm-slim AS deps
WORKDIR /app
COPY studio/package.json studio/package-lock.json ./
RUN npm ci --no-audit --no-fund

FROM node:22-bookworm-slim AS build
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY --from=deps /app/node_modules ./node_modules
COPY studio/ ./
# next.config.ts sets output: "standalone"; keep the default .next folder.
RUN unset NEXT_DIST_DIR && npm run build

FROM node:22-bookworm-slim AS run
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0
RUN groupadd --system --gid 10001 polis \
 && useradd --system --uid 10001 --gid polis --home-dir /app --shell /usr/sbin/nologin polis
COPY --from=build --chown=10001:10001 /app/public ./public
COPY --from=build --chown=10001:10001 /app/.next/standalone ./
COPY --from=build --chown=10001:10001 /app/.next/static ./.next/static

USER 10001:10001
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["node", "-e", "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.status<500?0:1)).catch(()=>process.exit(1))"]

CMD ["node", "server.js"]
