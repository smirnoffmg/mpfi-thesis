FROM python:3.6-slim
# bullseye is past its support; its packages live on archive.debian.org now.
RUN echo "deb http://archive.debian.org/debian bullseye main" > /etc/apt/sources.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# The mercari competition closed in February 2018; versions released before that.
RUN pip install --no-cache-dir numpy==1.14.0 scipy==1.0.0 pandas==0.22.0 scikit-learn==0.19.1 \
    lightgbm==2.1.0 Cython==0.27.3 joblib==0.11
WORKDIR /work
