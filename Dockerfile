FROM python:3.12.7-slim

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential make htop && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["make", "run-local"]
