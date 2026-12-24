FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/xente
COPY requirements.txt /opt/xente/requirements.txt
COPY azure_ml/requirements.txt /opt/xente/azure-requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python -m pip install --no-cache-dir -r /opt/xente/requirements.txt \
    && python -m pip install --no-cache-dir -r /opt/xente/azure-requirements.txt
