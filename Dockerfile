FROM python:3.12-slim

WORKDIR /app
COPY . /app
# CPU-only torch first: the default Linux wheel pulls several GB of GPU libraries this app never uses.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# One worker on purpose: the rate limiter and cache live in process memory, and each worker
# would load its own copy of the models.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "120", "--bind", "0.0.0.0:8080", "app:app"]
