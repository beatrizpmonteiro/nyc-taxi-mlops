FROM python:3.11-slim

WORKDIR /app

# install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy source code
COPY src/ ./src/
COPY models/ ./models/

# expose port
EXPOSE 9001

# environment variables (override at runtime)
ENV MODEL_PATH=models/model.pkl
ENV PIPELINE_PATH=models/pipeline.pkl
ENV PORT=9001

# run the FastAPI app
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "9001"]
