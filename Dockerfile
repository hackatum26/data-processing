FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.7.21 /uv /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
# add --extra gemini to use LLM_PROVIDER=gemini
RUN uv sync --locked --no-dev --no-install-project
COPY base.toml ./
COPY base ./base
COPY pipeline ./pipeline
COPY scripts ./scripts
# Secrets (.env) are never part of the image: compose passes them at container start (see .dockerignore).
ENTRYPOINT ["uv", "run", "--no-dev", "python", "-m", "pipeline"]
CMD ["all"]
