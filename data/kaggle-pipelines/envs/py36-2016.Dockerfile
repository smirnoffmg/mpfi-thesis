FROM python:3.6-slim
# bullseye is past its support; its packages live on archive.debian.org now.
RUN echo "deb http://archive.debian.org/debian bullseye main" > /etc/apt/sources.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.12.1 scipy==0.19.1 pandas==0.19.2 scikit-learn==0.18.2
# The last xgboost release before the competition closed (2016-05-02); PyPI has no built library for it.
# Its 2016 C++ needs -fpermissive under gcc 10.
RUN git clone --recursive --branch 0.47 --depth 1 https://github.com/dmlc/xgboost /opt/xgboost \
    && cd /opt/xgboost && make -j4 CXX="g++ -fpermissive -Wno-narrowing"
# Its setup.py names an absolute path that today's setuptools refuses; the package runs from source.
ENV PYTHONPATH=/opt/xgboost/python-package
WORKDIR /work
