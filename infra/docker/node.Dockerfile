# One image recipe for every Node service in the monorepo.
# Build context: repo root. Args pick the workspace:
#   WORKSPACE=@omnirecord/api  WORKSPACE_DIR=services/api
FROM node:22-bookworm-slim AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
COPY . .
RUN yarn install --frozen-lockfile --non-interactive
ARG WORKSPACE
RUN yarn db:generate && yarn build:packages && yarn workspace "${WORKSPACE}" build

FROM node:22-bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ENV NODE_ENV=production
COPY --from=build --chown=node:node /repo /repo
ARG WORKSPACE_DIR
WORKDIR /repo/${WORKSPACE_DIR}
USER node
CMD ["node", "dist/main.js"]
