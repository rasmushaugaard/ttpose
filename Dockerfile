# Replication image for ttpose (ICRA 2024). CPU only: no GPU and no robot needed.
#
#   docker build -t ttpose:demo .
#   mkdir -p out
#   docker run --rm --init --cpus=2 --memory=12g --user "$(id -u):$(id -g)" -v "$PWD/out":/output ttpose:demo
#
# Other runs: append one of these to the command.
#   run_demo.sh containment extra    is the true pose in the returned set? 90 more cases, 2 GB, 20 to 30 min
#   run_demo.sh containment paper    the same for the 5 cases of the paper, 7 GB, 5 to 11 min
#   run_demo.sh std03                real data with a standard deviation of 0.3 mm, 8 GB, about 15 min
#   run_demo.sh seeds 2 3 4          Fig. 2 for other random seeds, 8 GB, about 6 min per seed
#
# Default run: 20 min to 1 hour on 2 CPUs. The largest process needed 7.6 GB of RAM (6 GB is not enough).
# It ends with RESULT: FAIL, because some sizes differ from the paper (see docker/REPLICATION_LOG.md).
FROM python:3.10-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ git libegl1 libgl1 libgomp1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# ur_rtde (robot interface) is left out: only ttpose.robot imports it.
COPY docker/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir -r /opt/requirements.txt

COPY . /opt/ttpose
RUN pip install --no-cache-dir --no-deps /opt/ttpose \
    && chmod -R a+rX /opt/ttpose \
    && useradd --create-home demo \
    && mkdir /output && chown demo /output

ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1 HOME=/tmp OUTPUT_DIR=/output PATH=/opt/ttpose/docker:$PATH
WORKDIR /output
USER demo
CMD ["run_demo.sh"]
