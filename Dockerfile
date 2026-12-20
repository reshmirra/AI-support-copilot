FROM python:3.12-slim
WORKDIR /app
# Install CPU-only PyTorch first, then the rest
RUN pip install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
COPY llmops-env/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code and policy data
COPY llmops-env/*.py ./
COPY data/ ./data/

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]