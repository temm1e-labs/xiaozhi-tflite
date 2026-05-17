# xiaozhi-tflite

> A TFLite-Micro wake-word backend for [XiaoZhi (78/xiaozhi-esp32)](https://github.com/78/xiaozhi-esp32) — drop-in alongside the stock `EspWakeWord` / `AfeWakeWord` / `CustomWakeWord` backends. Load any INT8 `.tflite` produced by the [microWakeWord](https://github.com/kahrendt/microWakeWord) training pipeline directly into XiaoZhi firmware. Targets ESP32-S3 / ESP32-P4 with PSRAM.

## Why

XiaoZhi's stock wake-word backend is ESP-SR WakeNet — Espressif's closed-source dilated-convolution architecture in a proprietary `wn9_*.bin` format. Custom training requires either submitting a corpus to Espressif (3-week turnaround, free, requires 500+ real speakers) or paying [CustomESP-SR.com](https://custom-espsr.com/) ($1k/word, 10 days).

If you already train wake-word models with the open-source [microWakeWord](https://github.com/kahrendt/microWakeWord) pipeline (MixedNet INT8 TFLite, runs in ESPHome's `micro_wake_word` component), there is no public converter to ESP-SR. **This repo bridges that gap** by adding a fourth `WakeWord` backend to XiaoZhi that runs your `.tflite` directly via `espressif/esp-tflite-micro`.

See [`RELEASE_PROTOCOL.md`](https://github.com/temm1e-labs/customWakeWord/blob/main/RELEASE_PROTOCOL.md) in the upstream training repo for the full firmware-target matrix and why this backend exists.

## Status

**v0 — scaffolding + adapter, inference stubbed.** The XiaoZhi integration (Kconfig + patch + component registration + embedded-model loading) is complete and builds. The actual TFLite invocation in `src/mww_core.cc` is a documented stub that always returns "no detection" — needed because the streaming-inference loop from ESPHome's `micro_wake_word.cpp` is a non-trivial 800 LOC port that warrants its own iteration. See [`docs/PORTING_NOTES.md`](docs/PORTING_NOTES.md).

**What works today:**
- Component compiles + links into XiaoZhi firmware
- Kconfig wires `USE_TFLITE_WAKE_WORD` into XiaoZhi's `WAKE_WORD_TYPE` choice
- `audio_service.cc` patch picks the TFLite backend at runtime
- Embedded `.tflite` is bundled via `EMBED_FILES` and resolved at boot
- Adapter implements all 9 methods of XiaoZhi's `WakeWord` interface (stereo→mono, lock-free start/stop, callback wiring)

**What does not work yet (tracked in PORTING_NOTES.md):**
- The TFLite interpreter inside `MwwCore::FeedPCM()` is a stub. No wake events will fire.
- Once the ESPHome port lands, the same hardware path + the same `.tflite` you ship to ESPHome will run on XiaoZhi.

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

```bash
# 1. Clone XiaoZhi and this repo as siblings
git clone https://github.com/78/xiaozhi-esp32.git
git clone https://github.com/temm1e-labs/xiaozhi-tflite.git

# 2. Drop your .tflite into the component
cp /path/to/your-wakeword-v0.tflite \
   xiaozhi-tflite/components/tflite_wake_word/models/your_wakeword_v0.tflite

# 3. Apply patch + symlink component into XiaoZhi
cd xiaozhi-esp32
../xiaozhi-tflite/scripts/apply.sh .

# 4. Configure and build
idf.py set-target esp32s3
idf.py menuconfig
#   → Component config → Wake Word Implementation Type
#       → TFLite-Micro wake word (microWakeWord .tflite)
#   → TFLite-Micro wake-word backend
#       → Embedded model symbol name: "your_wakeword_v0"
#       → Display label: "hey"
#       → Probability cutoff: 85
idf.py build flash monitor
```

Boot log will show `MwwCore stub initialized: model=<N> bytes ...` confirming the model loaded. Wake detection itself is gated on the porting work in `mww_core.cc`.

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
