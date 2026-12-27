# EcoRestore Gen — Production Container (5th-Year Engineering MLOps Deliverable)
FROM python:3.11-slim

WORKDIR /app

# System dependencies for OpenCV & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt flask lpips scipy

COPY . .

EXPOSE 7860
ENV PYTHONUNBUFFERED=1

CMD ["python", "app/ecorestore_studio.py"]
