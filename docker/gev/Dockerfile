# GEV (God's Eye View) Service Dockerfile
FROM node:20-alpine

WORKDIR /app

# Install dependencies
COPY package*.json ./
RUN npm install --production

# Copy application code
COPY server.js ./
COPY public/ ./public/

EXPOSE 4173

ENV NODE_ENV=production
ENV PORT=4173

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD wget --no-verbose --tries=1 --spider http://localhost:4173/health || exit 1

CMD ["node", "server.js"]