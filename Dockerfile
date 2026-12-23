# CPU image for running the Streamlit app or the inference API.
FROM python:3.12-slim

WORKDIR /app

# System libs Pillow/torch need at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo libpng16-16 && rm -rf /var/lib/apt/lists/*

# CPU torch first (kept out of pyproject so GPU users can choose their own build).
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY lungct ./lungct
RUN pip install --no-cache-dir -e ".[app,serve]"

COPY . .

EXPOSE 8501 8000
# Default: the Streamlit app. Override the command to run the API instead:
#   docker run -p 8000:8000 lungct uvicorn serve:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
