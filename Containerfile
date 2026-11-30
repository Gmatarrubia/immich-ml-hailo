FROM ghcr.io/immich-app/immich-machine-learning:v3.4.2@sha256:0cd97dedf573d2fd4a94fb0ff35b3c42edd04b32da3532e0fa3033e176e3bc55 AS immich

FROM immich AS artifacts
WORKDIR /downloads
COPY checksums.sha256 assets/hailort_5.3.0_arm64.deb assets/hailort-5.3.0-cp313-cp313-linux_aarch64.whl assets/*.hef assets/*.npz ./
RUN sha256sum --check checksums.sha256 && \
    dpkg-deb -x hailort_5.3.0_arm64.deb /runtime && \
    /usr/local/bin/python -m pip install --no-index --no-deps --no-cache-dir \
        --target /bindings ./hailort-5.3.0-cp313-cp313-linux_aarch64.whl

FROM immich
RUN apt-get update && \
    apt-get install -y --no-install-recommends libusb-1.0-0 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=artifacts /runtime/usr/bin/hailortcli /usr/bin/hailortcli
COPY --from=artifacts /runtime/usr/lib/libhailort.so.5.3.0 /usr/lib/libhailort.so.5.3.0
COPY --from=artifacts /bindings/ /opt/venv/lib/python3.13/site-packages/
COPY --from=artifacts /runtime/usr/share/doc/ /usr/share/doc/
COPY --from=artifacts /downloads/*.hef /downloads/*.npz /opt/hailo/
COPY src/hailo_runtime.py src/hailo_models.py /usr/src/immich_ml/
COPY src/install_hailo.py /usr/local/share/install_hailo.py
ENV HAILORT_LOGGER_PATH=/tmp
RUN ldconfig && \
    hailortcli --version && \
    python /usr/local/share/install_hailo.py && \
    python -c 'from immich_ml.pipeline import PipelineRequest'

ENV IMMICH_HOST=0.0.0.0 \
    MACHINE_LEARNING_WORKERS=1 \
    IMMICH_HAILO_ENABLED=1 \
    IMMICH_HAILO_FACE=1 \
    IMMICH_HAILO_OCR=1
