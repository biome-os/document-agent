FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr poppler-utils libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# Pin cryptography before installing requirements — cryptography>=44 ships
# manylinux_2_34 wheels that cause SIGILL on some aarch64 Docker environments.
# pdfminer.six pulls it in transitively. easyocr is excluded (torch also crashes).
RUN pip install --no-cache-dir "cryptography==42.0.8" \
    && pip install --no-cache-dir $(grep -v easyocr requirements.txt | tr '\n' ' ')
COPY . .
ENV ORCHESTRATOR_URL=http://host.docker.internal:8000
ENV DOC_ALLOWED_PATHS=/data
CMD ["python", "main.py"]
