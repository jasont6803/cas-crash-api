FROM python:3.12-slim
WORKDIR /app
COPY requirements-prod.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/
COPY data/cas_crashes_sample.csv ./data/cas_crashes_sample.csv
COPY train.py .
RUN python train.py
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]