FROM python:3.13-slim
WORKDIR /app
COPY service-requirements.txt .
RUN python -m pip install --no-cache-dir -r service-requirements.txt
COPY service.py .
USER 10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
