# xiaozhi-tflite

> A TFLite-Micro wake-word backend for [XiaoZhi (78/xiaozhi-esp32)](https://github.com/78/xiaozhi-esp32) — drop-in alongside the stock `EspWakeWord` / `AfeWakeWord` / `CustomWakeWord` backends. Load any INT8 `.tflite` produced by the [microWakeWord](https://github.com/kahrendt/microWakeWord) training pipeline directly into XiaoZhi firmware. Targets ESP32-S3 / ESP32-P4 with PSRAM.

## Why

XiaoZhi's stock wake-word backend is ESP-SR WakeNet — Espressif's closed-source dilated-convolution architecture in a proprietary `wn9_*.bin` format. Custom training requires either submitting a corpus to Espressif (3-week turnaround, free, requires 500+ real speakers) or paying [CustomESP-SR.com](https://custom-espsr.com/) ($1k/word, 10 days).

If you already train wake-word models with the open-source [microWakeWord](https://github.com/kahrendt/microWakeWord) pipeline (MixedNet INT8 TFLite, runs in ESPHome's `micro_wake_word` component), there is no public converter to ESP-SR. **This repo bridges that gap** by adding a fourth `WakeWord` backend to XiaoZhi that runs your `.tflite` directly via `espressif/esp-tflite-micro`.

See [`RELEASE_PROTOCOL.md`](https://github.com/temm1e-labs/customWakeWord/blob/main/RELEASE_PROTOCOL.md) in the upstream training repo for the full firmware-target matrix and why this backend exists.

## Status

**v0 — feature-complete in software, awaiting on-device verification.** The full TFLite-Micro streaming inference path is implemented in `src/mww_core.cc` — audio frontend (spectrogram preprocessor with PCAN gain control + noise reduction), 20-op `MicroMutableOpResolver`, PSRAM-backed tensor + variable arenas, sliding-window probability buffer with cooldown, and tensor-shape validation that matches the microWakeWord training contract. Heavily derived from ESPHome's `micro_wake_word` component (Apache-2.0, preserved verbatim in `src/_reference/`).

**What works today:**
- Adapter implements all 9 methods of XiaoZhi's `WakeWord` interface (stereo→mono, lock-protected start/stop, callback wiring)
- `MwwCore` does real TFLite-Micro inference: FrontendProcessSamples → quantize → tensor input → Invoke → sliding-window detect with cooldown
- Embedded `.tflite` bundled via `EMBED_FILES`, resolved at link time
- Kconfig wires `USE_TFLITE_WAKE_WORD` into XiaoZhi's `WAKE_WORD_TYPE` choice
- `audio_service.cc` patch picks the TFLite backend at runtime
- All allocations go to PSRAM via `heap_caps_aligned_alloc` (Kconfig gates on SPIRAM)

**What needs hardware verification (next step):**
- Flash on ESP32-S3-BOX-3 + confirm boot log shows `MwwCore ready: model=N B, stride=M, ...`
- Speak the wake phrase in front of the mic, observe the XiaoZhi LLM conversation engages
- Hard-negative phrases (e.g. for the greet model: "hey there", "say hello") should NOT fire
- See [`docs/PORTING_NOTES.md`](docs/PORTING_NOTES.md) for the full testing checklist

## Layout

```
xiaozhi-tflite/
├── components/tflite_wake_word/         ← drop-in ESP-IDF component
│   ├── CMakeLists.txt                     embed model + register sources
│   ├── Kconfig                            backend-specific knobs
│   ├── idf_component.yml                  espressif/esp-tflite-micro dep
│   ├── cmake/embedded_model_symbol.h.in   configure_file template
│   ├── include/tflite_wake_word.h         XiaoZhi WakeWord interface adapter (public)
│   ├── src/
│   │   ├── tflite_wake_word.cc            adapter impl — mirrors esp_wake_word.cc
│   │   ├── mww_core.{h,cc}                stripped TFLite-Micro inference core
│   │   └── _reference/                    ESPHome micro_wake_word source, verbatim
│   └── models/                            drop your .tflite here
│
├── patches/xiaozhi-esp32.patch          ← 3-file upstream edit
├── scripts/apply.sh                     ← symlink + patch helper
├── docs/PORTING_NOTES.md                ← next-step engineering notes
├── README.md
└── LICENSE
```

## Quickstart

The repo ships with a default model — **`greet_wakeword_v0.tflite`** (60 kB,
fires on "hey", "hi", "hello") — so you can clone-apply-build with zero extra
fetches. To use a different microWakeWord-trained model see
[Swap in a custom model](#swap-in-a-custom-model) below.

```bash
# 1. Clone XiaoZhi and this repo as siblings
git clone https://github.com/78/xiaozhi-esp32.git
git clone https://github.com/temm1e-labs/xiaozhi-tflite.git

# 2. Apply patch + symlink component into XiaoZhi
cd xiaozhi-esp32
../xiaozhi-tflite/scripts/apply.sh .

# 3. Configure and build (defaults to the bundled greet model)
idf.py set-target esp32s3
idf.py menuconfig
#   → Component config → Wake Word Implementation Type
#       → TFLite-Micro wake word (microWakeWord .tflite)
idf.py build flash monitor
```

Boot log should show:

```
I (xxxx) MwwCore: ready: model=60000 B, stride=3, cutoff=85%, window=5, arena=32 KB
```

Then say "hey" / "hi" / "hello" — XiaoZhi's LLM conversation engages.

### Swap in a custom model

```bash
# Option A — auto-download from HF Hub
scripts/fetch_model.sh nagisanzeninz/tofu-wakeword-v0

# Option B — manual drop
cp /path/to/your-wakeword-v0.tflite \
   components/tflite_wake_word/models/your_wakeword_v0.tflite

idf.py menuconfig
#   → TFLite-Micro wake-word backend
#       → Embedded model symbol name: your_wakeword_v0
#       → Display label: hey
#       → Probability cutoff: 85
idf.py build flash
```

### Verify the build path locally (no hardware needed)

```bash
# Docker compile-only smoke test — pulls espressif/idf:release-v5.3 (~1.5 GB
# one-time) and builds the patched firmware. Useful in CI / pre-flight.
scripts/docker_build.sh esp32s3
```

## Hardware support

**Tier 1 (recommended for first test): ESP32-S3-BOX-3**
- Espressif's reference board. ES8311 codec, dual INMP441 mics, 8 MB PSRAM, 16 MB flash. Public BSP. Well-supported by XiaoZhi.

**Tier 1 (other known-good):**
- Any ESP32-S3 with ≥4 MB PSRAM (`bread-compact-esp32-s3`, M5Stack CoreS3, etc.). XiaoZhi gates `USE_AFE_WAKE_WORD` and `USE_TFLITE_WAKE_WORD` on `(IDF_TARGET_ESP32S3 || IDF_TARGET_ESP32P4) && SPIRAM`.

**Tier 2 (untested, should work after porting):**
- ESP32-P4
- Any custom XiaoZhi board variant with the same chip + PSRAM requirements

**Not supported (no PSRAM):**
- ESP32, ESP32-C3, ESP32-C5, ESP32-C6 — the model + tensor arena + audio buffers don't fit in internal SRAM. Use `USE_ESP_WAKE_WORD` (WakeNet, no AFE) instead on these chips.

## Kconfig options

All under `Component config → TFLite-Micro wake-word backend`:

| Option | Default | Purpose |
|---|---|---|
| `TFLITE_WW_MODEL_NAME` | `greet_wakeword_v0` | Basename of the embedded `.tflite` |
| `TFLITE_WW_WAKE_WORD_LABEL` | `hey` | String passed to the wake callback on fire |
| `TFLITE_WW_PROBABILITY_CUTOFF` | `85` | Sliding-window threshold (0-100 percent) |
| `TFLITE_WW_SLIDING_WINDOW_SIZE` | `5` | Number of 30 ms slices to average |
| `TFLITE_WW_TENSOR_ARENA_KB` | `32` | TFLite-Micro arena size in KB |

## Limitations vs `EspWakeWord`

- **No Opus pre-wake buffering** — XiaoZhi's `EncodeWakeWordData()` / `GetWakeWordOpus()` are no-ops here, matching `EspWakeWord`. The `AfeWakeWord` backend is the only one that does pre-wake cloud verification. If you want that, the right move is to combine AFE for audio capture with TFLite for the decision — not in scope for v0.
- **Single model per build** — `EMBED_FILES` bakes one `.tflite` into the firmware. Re-flash to swap models. Future work: SPIFFS-partition-loaded model so OTA model swap is possible.
- **Mono-only** — stereo audio is downsampled by dropping the right channel before the model sees it, same as `EspWakeWord`. microWakeWord models are trained on mono.

## License

Apache-2.0. Same license as XiaoZhi and ESPHome's `micro_wake_word` component, which most of the porting work derives from.

The verbatim ESPHome source in `src/_reference/` is reproduced under the project's original Apache-2.0 license — see `src/_reference/` for the upstream provenance.
