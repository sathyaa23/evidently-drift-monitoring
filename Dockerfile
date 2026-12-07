FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

RUN useradd --create-home appuser && mkdir -p /app/reports && chown appuser /app/reports
USER appuser

ENV REPORT_DIR=/app/reports
CMD ["python", "-m", "src.monitor"]
