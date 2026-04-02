FROM python:3.12-slim

WORKDIR /app

# System deps for faiss / numpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY generate_companies.py .
COPY cluster_companies.py .
COPY data_view.py .
COPY run.sh .
COPY app.py .
COPY .streamlit/ .streamlit/

RUN chmod +x run.sh

EXPOSE 8501

# Default: run the Streamlit app
# Override with: docker run ... bash run.sh  (for batch pipeline)
CMD ["streamlit", "run", "app.py"]
