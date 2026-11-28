FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.7.21 /uv /bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY pipeline ./pipeline
CMD ["uv", "run", "--no-dev", "python", "-m", "pipeline", "all"]
