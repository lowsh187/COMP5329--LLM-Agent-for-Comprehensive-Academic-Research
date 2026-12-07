FROM node:22-bookworm-slim AS build
WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci
COPY frontend .
ENV VITE_RESEARCH_DEPLOYED=true
RUN npm run build

FROM caddy:2
ARG CADDY_CONFIG=deploy/Caddyfile
COPY --from=build /app/dist /srv/site
COPY ${CADDY_CONFIG} /etc/caddy/Caddyfile
