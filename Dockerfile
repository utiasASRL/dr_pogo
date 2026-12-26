# Dr-PoGO, offline pipeline of the paper (branch "offline"): DRO odometry, RaPlace, coarse and fine registration, PoGO.
#
#   python3 docker/demo/fetch_boreas.py data/boreas boreas-2020-11-26-13-58        # 1.7 GB, public bucket, no account
#   docker build -t dr_pogo:demo .
#   mkdir -p results && chmod 777 results
#   docker run --rm --gpus all -v "$PWD/data/boreas":/data/boreas:ro -v "$PWD/results":/results dr_pogo:demo
#
# The results folder must be writable by user 1000. Without --gpus all the pipeline runs on the CPU, much slower.
# Other sequences: append their names to the command, see docker/demo/run_demo.py --help.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=20
RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        build-essential ca-certificates cmake git libceres-dev libeigen3-dev libyaml-cpp-dev \
        python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# requirements.txt has no versions: these are pinned. Separate layers, so an interrupted download costs less.
RUN pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
RUN pip install torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
RUN pip install numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 matplotlib==3.10.6 scikit-learn==1.7.2 \
        scikit-image==0.25.2 opencv-python-headless==4.12.0.88 pyyaml==6.0.2
# pyboreas asks for opencv-python (GUI build); the headless build above has the same modules
ARG PYBOREAS_COMMIT=3bfb93f06acfec148de1bc24a103818aa86a718b
RUN pip install asrl-pysteam==1.1.0 && pip install --no-deps "git+https://github.com/utiasASRL/pyboreas.git@${PYBOREAS_COMMIT}"

COPY . /opt/dr_pogo
RUN cmake -S /opt/dr_pogo/pogo -B /opt/dr_pogo/pogo/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/dr_pogo/pogo/build -j3

COPY docker/demo /opt/demo
RUN userdel -r ubuntu && useradd -m -u 1000 demo && mkdir -p /results && chown demo /results
USER demo
ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1
WORKDIR /results
ENTRYPOINT ["python3", "/opt/demo/run_demo.py"]
CMD ["boreas-2020-11-26-13-58"]
