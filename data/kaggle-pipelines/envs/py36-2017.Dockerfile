FROM python:3.6-slim
RUN pip install --no-cache-dir numpy==1.13.3 scipy==1.0.1 pandas==0.20.3 scikit-learn==0.19.2
WORKDIR /work
