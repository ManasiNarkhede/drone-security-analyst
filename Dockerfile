FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY drone_agent drone_agent
RUN useradd --no-create-home app
USER app
# One process only: active patrols are held in memory.
CMD ["sh", "-c", "exec uvicorn drone_agent.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
