# Immich ML on Raspberry Pi AI HAT+ 2

A standalone ARM64 Podman image for a Raspberry Pi 5 with the **AI HAT+ 2 (Hailo-10H)**. It extends the official Immich **v3.4.2** CPU ML image, so it can run on a different machine from Immich and needs no Immich server patch, database access, or photo-library mount.

| Immich workload | Backend |
| --- | --- |
| Smart Search: image embeddings for `ViT-B-32__openai` | **Hailo-10H** |
| Smart Search: text queries or any other CLIP model | CPU (Immich ONNX Runtime) |
| Facial Recognition: detection and embeddings for `buffalo_l` | **Hailo-10H** by default; set `IMMICH_HAILO_FACE=0` for CPU |
| OCR: detection and transcription for `PP-OCRv5_mobile` or `CH__PP-OCRv5_mobile` | **Hailo-10H** by default; set `IMMICH_HAILO_OCR=0` for CPU |
| Other face and OCR models | CPU (Immich ONNX Runtime) |

The face and OCR adapters use Hailo Model Zoo exports, not the exact Immich ONNX graphs. On an existing installation, set `IMMICH_HAILO_FACE=0` before upgrading if you want to keep generating CPU embeddings until you can test face grouping. Immich still clusters faces on the server; the HAT accelerates detection and embedding inference in the ML service. A selected Hailo model failure is reported as an error, not silently redirected to CPU.

## Install on the Pi

1. Use **64-bit Raspberry Pi OS Trixie** with the **Hailo-10H 5.3.0 driver, firmware, and HailoRT** installed on the host. This container only bundles the user-space runtime and Python bindings; it does not install or upgrade the Pi's driver. Install the other prerequisites:

   ```sh
   sudo apt update
   sudo apt install podman curl jq unzip
   ```

   Verify the device before building the image:

   ```sh
   uname -m                            # aarch64
   hailortcli --version               # this image uses HailoRT 5.3.0
   hailortcli fw-control identify     # Device Architecture: HAILO10H
   ls -l /dev/h1x-0
   ```

   The upstream 5.3.0 PCIe driver uses `/dev/h1x-0` for its first device, not `/dev/hailo0`. If you only see `/dev/hailo0`, check that the matching kernel driver is installed and loaded; upgrading `hailortcli` alone does not upgrade the driver. Do not install the Hailo-8/8L stack for this HAT.

2. From this project directory on the Pi, download the verified assets and build:

   ```sh
   bash scripts/fetch-assets.sh
   podman build --platform linux/arm64 -t localhost/immich-ml-hailo:3.4.2 .
   ```

   The fetch script downloads five HEFs (CLIP and face from Model Zoo v5.1.0, OCR from v5.2.0), the OCR character map, and Hailo's ARM64 HailoRT 5.3.0 runtime package and matching Python 3.13 wheel. It checks all artifacts against [checksums.sha256](./checksums.sha256) and reuses valid local copies. The build rechecks them and bundles the models and user-space runtime. Stock CPU models download on first use and are persisted in `/cache`.

3. If the full Immich stack runs on this Pi, use [the Compose setup](#run-with-the-immich-compose-stack). For a separate ML host, set `PI_LAN_IP` to the Pi address reachable from the **Immich server container**, then start the service:

   ```sh
   PI_LAN_IP=192.168.1.50
   podman volume create immich-ml-hailo-cache
   podman run -d --name immich-ml-hailo --restart=unless-stopped \
     --device /dev/h1x-0:/dev/h1x-0 --group-add keep-groups \
     -p "$PI_LAN_IP:3003:3003" \
     -v immich-ml-hailo-cache:/cache \
     localhost/immich-ml-hailo:3.4.2
   curl -fsS "http://$PI_LAN_IP:3003/ping"
   ```

   Rootless Podman needs permission to open `/dev/h1x-0` on the host. `--group-add keep-groups` preserves supplementary groups with `crun`; log out and back in after any group change. If needed, use rootful Podman (`sudo podman` for **build, volume and run**, omitting `--group-add keep-groups`). Do not use `--privileged` or make the device world-writable. Keep one ML worker and one accelerator container per device. The service has no built-in authentication or TLS; firewall port 3003 to the Immich host and do not expose it to the internet. It receives thumbnails and search text from Immich.

## Run With the Immich Compose Stack

Use [compose.yml](./compose.yml) to replace the stock ML service without changing the server, Redis/Valkey, or PostgreSQL services. First build the local image as above using the same Podman user that runs your stack, and pin the server to `IMMICH_VERSION=v3.4.2` in the stack's `.env`. If `podman compose version` reports a missing provider, install `podman-compose` with `sudo apt install podman-compose`.

Copy [compose.yml](./compose.yml) into your Immich stack directory as `compose.hailo.yml`. From that directory, put your existing stack file first (`compose.yml` in this example; use `docker-compose.yml` if that's its name):

```sh
podman compose -f compose.yml -f compose.hailo.yml config
podman compose -f compose.yml -f compose.hailo.yml up -d
podman compose -f compose.yml -f compose.hailo.yml exec immich-machine-learning hailortcli fw-control identify
```

Keep the same project name (including any `-p` flag you already use) to reuse the existing volumes. If your stack uses a custom cache mount, copy that mount into the override in place of `model-cache:/cache`. Remove any old ML `extends`, GPU/device settings, or published `ports` from the base ML service; an override does not remove inherited settings. If you prefer a single file, replace the existing `services.immich-machine-learning` stanza with the one from [compose.yml](./compose.yml), retaining any custom network shared with `immich-server` and the existing cache volume declaration. Add the `model-cache` declaration only if it is missing and you use that mount.

For **rootless Podman** where `/dev/h1x-0` access comes from a supplementary group, ensure your user belongs to that group and use `crun`. Add `group_add: [keep-groups]` under `immich-machine-learning` and use the local `podman-compose` provider (`export PODMAN_COMPOSE_PROVIDER=podman-compose`) so the setting is passed directly to Podman. Leave it out for rootful Podman. Stop any standalone Hailo ML container before starting the Compose service. If your device has a different index, set `HAILO_DEVICE` in the Compose `.env` to its actual path; keep the same path inside the container.

Set the Immich ML URL to `http://immich-machine-learning:3003`. No host port is published. Face and OCR acceleration are enabled by default for the supported models below. To keep either pipeline on CPU, set `IMMICH_HAILO_FACE=0` or `IMMICH_HAILO_OCR=0` in the stack's `.env` and rerun `up -d` with the same Compose files.

## Connect Immich

1. Match the Immich server version to the image (**v3.4.2**). In **Administration → Settings → Machine Learning Settings**, enable ML and set the URL to `http://immich-machine-learning:3003` for the same Compose stack or `http://<PI_LAN_IP>:3003` for a separate ML host. Remove other ML URLs while testing so they cannot mask failures.
2. Under **Smart Search**, set the model to `ViT-B-32__openai`. Start with a small test library. Run the Smart Search job on some assets and confirm text search can find them. If changing from another model, run **Smart Search → All** after testing.
3. In Immich, enable **Facial Recognition** with `buffalo_l` and **OCR** with `PP-OCRv5_mobile` or its `CH__PP-OCRv5_mobile` alias. Other variants, including language-specific OCR models, stay on CPU. To keep a supported model on CPU with standalone Podman, recreate the container with `-e IMMICH_HAILO_FACE=0` or `-e IMMICH_HAILO_OCR=0` as needed.
4. Check the logs for `Using Hailo for` and the HEF names. For Compose, run `podman compose -f compose.yml -f compose.hailo.yml logs immich-machine-learning`; for the standalone container, run `podman logs immich-ml-hailo`. For per-inference confirmation, set `IMMICH_LOG_LEVEL=debug` in the ML container's environment and look for `Ran Hailo inference`. `/ping` alone does not test the accelerator. To warm CLIP at startup, set `MACHINE_LEARNING_PRELOAD__CLIP__VISUAL=ViT-B-32__openai` in the same environment.

## Validate Before Reindexing

Run the ML API smoke check with an ordinary local photo:

```sh
bash scripts/check-clip.sh "http://$PI_LAN_IP:3003" sample.jpg
bash scripts/check-face-ocr.sh "http://$PI_LAN_IP:3003" clear-face.jpg clear-text.jpg
```

The second check expects at least one face and one readable line. Verify the four HEF names in the debug logs to confirm neither pipeline ran on CPU. Compare recognized text to the source image, and check face grouping on a separate test library. OCR uses a fixed `544×960` detection canvas and `48×320` recognition crops; small print, portrait pages and long lines can lose detail compared with Immich’s CPU models.

**Do not assume existing `buffalo_l` CPU embeddings and Hailo ArcFace embeddings are interchangeable.** Test grouping before switching an existing instance to Hailo face inference. Back up the database before regenerating face detections and embeddings; this can change clusters and person assignments. Rerunning the server-side clustering job alone does not regenerate embeddings. Do not mix CPU and Hailo face inference across ML endpoints for the same library.

For an embedding comparison, start a temporary **CPU-only reference** on the Pi without passing the device:

```sh
podman run -d --rm --name immich-ml-cpu-check \
  -e IMMICH_HAILO_ENABLED=0 -p 127.0.0.1:3004:3003 \
  -v immich-ml-cpu-cache:/cache localhost/immich-ml-hailo:3.4.2
bash scripts/check-clip.sh "http://$PI_LAN_IP:3003" sample.jpg http://127.0.0.1:3004
podman stop immich-ml-cpu-check
```

The comparison reports cosine similarity between CPU and Hailo image embeddings for the same photo (default minimum `0.90`, configurable via `MIN_CLIP_COSINE`). Repeat on varied photos and check representative queries. Even with the same model family and dimension, quantization and model export can shift embeddings; passing a few samples is not a guarantee of matching rankings. Back up your database before a full reindex. If you see poor parity, leave Hailo disabled or revert the ML URL to the stock service. Reindex if you need to replace vectors already generated by the other backend.

## Troubleshoot Hailo Device Error 74

`HAILO_OUT_OF_PHYSICAL_DEVICES (74)` means HailoRT could not claim a device. This can happen when none is visible or when another process already owns it. CLIP, face, and OCR share one Hailo device in a single ML worker; they do not need separate devices.

1. Stop **only** the ML service, then check the device on the Pi. Use the same Compose files and project name as for `up`:

   ```sh
   podman compose -f compose.yml -f compose.hailo.yml stop immich-machine-learning
   ls -l /dev/h1x-0
   sudo fuser -v /dev/h1x-0
   hailortcli fw-control identify
   ```

   If `fuser` shows a process with the device open, identify it and stop the corresponding app or container if safe. An old standalone `immich-ml-hailo` container, a second ML replica, or another Hailo application can compete for the device. Check both `podman ps` and `sudo podman ps` if you've used both modes. Keep one ML container and `MACHINE_LEARNING_WORKERS=1`.

2. If host identification fails, try `sudo hailortcli fw-control identify`. If only root succeeds, fix host access using the device's owning group. If neither succeeds and no other app is using the accelerator, check `sudo journalctl -k -b | grep -i hailo` and verify the host driver, firmware, and HailoRT versions before changing the container.

3. If host identification succeeds, check the device from the ML container:

   ```sh
   podman compose -f compose.yml -f compose.hailo.yml up -d --no-deps immich-machine-learning
   podman compose -f compose.yml -f compose.hailo.yml exec immich-machine-learning ls -l /dev/h1x-0
   podman compose -f compose.yml -f compose.hailo.yml exec immich-machine-learning hailortcli fw-control identify
   ```

   If the host has the node but the container does not, check the merged `config` for `/dev/h1x-0:/dev/h1x-0` (or your configured path). If rootless Podman can see the node but can't open it, use the actual device group with `crun` and `group_add: [keep-groups]` as described above, then recreate the ML container. If identification works inside the container but VDevice creation still fails, recheck competing processes and the effective worker count. Identification confirms access to the board, not that it is available for inference.

## Interface and Compatibility

- The [pinned Immich ML pipeline](https://github.com/immich-app/immich/blob/v3.4.2/machine-learning/immich_ml/pipeline.py) accepts `GET /ping` and multipart `POST /predict` with `entries` JSON and an `image` file or `text` field. The stock application still handles request validation, scheduling, response serialization, and CPU workflows. Visual responses return `imageWidth`, `imageHeight`, and `clip` (a JSON-encoded vector string) as expected by Immich.
- The [model adapters](./src/hailo_models.py) reuse Immich’s CLIP transforms, SCRFD landmark decoding and NMS, ArcFace alignment, and OCR box and crop routines. OCR decodes the Hailo CTC output with the matching Hailo character map. The stages share one scheduled Hailo device per worker and use float32 outputs; geometry and text decoding remain on CPU.
- This project verifies artifact checksums, image/source compatibility at build time, and HEF metadata. PCIe inference, throughput, and search quality still need the on-device checks above. If setup fails, compare host and image HailoRT versions and run `podman exec immich-ml-hailo hailortcli fw-control identify`. After fixing device access, restart the ML container to retry model loading.
