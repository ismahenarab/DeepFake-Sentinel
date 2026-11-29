
FROM python:3.11-slim

WORKDIR /app

ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000
ENV MLFLOW_MODEL_URI=models:/DeepFakeSentinel/2

RUN mkdir -p /app/data
ENV CASE_DB_PATH=/app/data/cases.db

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 --retries=10 -r requirements.txt

COPY app.py .
COPY api.py .
COPY deepfake_sentinel_final.pth .

EXPOSE 8000
EXPOSE 8501

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port 8000 & exec streamlit run app.py --server.address 0.0.0.0 --server.port 8501"]
