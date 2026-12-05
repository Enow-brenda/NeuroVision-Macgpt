FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
# Install CPU-only PyTorch wheels (much smaller than CUDA) then the rest
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /app/backend/requirements.txt

COPY backend /app/backend
COPY models /app/models
COPY streamlit_app.py /app/streamlit_app.py

ENV PORT=8501
EXPOSE 8501

CMD ["sh", "-c", "streamlit run backend/app.py --server.address 0.0.0.0 --server.port ${PORT} --server.headless true"]
