FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
# Install CPU wheels first so the frozen environment does not pull CUDA.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --no-deps --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu \
    && python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -m pip check
COPY garment_classifier/ garment_classifier/
COPY scripts/compare_models.py scripts/
RUN mkdir results && chown 10001:10001 results
ENV HF_HUB_OFFLINE=1 HOME=/tmp
USER 10001:10001
ENTRYPOINT ["python", "-m", "scripts.compare_models"]
CMD ["--help"]
