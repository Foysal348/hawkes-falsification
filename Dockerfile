# Exact environment of run 3 (GPU VM). Run with: docker run --gpus all -it <image>
FROM python:3.12.3-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir numba==0.61.2 numpy==2.2.6 scipy==1.15.3
RUN git clone https://github.com/ahmrr/HawkesTorch /opt/HawkesTorch \
 && cd /opt/HawkesTorch && git checkout ae72972b6c5ddae0062fc4759f2f656ff1e418bd
ENV PYTHONPATH=/opt/HawkesTorch/src
WORKDIR /work
COPY falsify/ falsify/
CMD ["python", "falsify/test_hawkes_fast.py"]
