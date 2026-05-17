# Porting notes — provenance + on-device verification

> **Status update (2026-05-17):** the port described below is now **complete in source** (commit landed alongside this note). `MwwCore::FeedPCM()` runs real TFLite inference via the espressif/esp-tflite-micro frontend + 20-op MicroMutableOpResolver. What remains is **on-device verification** — flash, real microphone, FP/FN sanity check. Sections 1–5 below document where each piece of the port came from, for future maintainers; the "estimated effort" + testing checklist at the bottom describe the verification work that's still needed.

## Provenance — what came from where

The upstream reference is preserved verbatim under [`components/tflite_wake_word/src/_reference/`](../components/tflite_wake_word/src/_reference/), copied from [esphome/esphome:esphome/components/micro_wake_word/](https://github.com/esphome/esphome/tree/dev/esphome/components/micro_wake_word) at clone time. Read those files alongside this doc — the variable names and structure here match the reference exactly.

## What to port, in order

### 1. Audio frontend (spectrogram preprocessor)

**Source:** `_reference/micro_wake_word.cc` → `MicroWakeWord::setup()` (lines ~70-150), plus `_reference/preprocessor_settings.h` for the constants.

**Goal:** populate `Impl::frontend_config_` and `Impl::frontend_state_` with the TFLM frontend constants. These describe the mel-filterbank, noise reduction, and PCAN gain control parameters that turn 16 kHz PCM into a 40-band int8 feature slice every 30 ms.

The constants (from `preprocessor_settings.h`) are fixed across all microWakeWord models — copy them as `static constexpr` into `mww_core.cc`.

**Includes needed:** `<frontend.h>`, `<frontend_util.h>` — both from `espressif/esp-tflite-micro`. They're transitively available via the existing PRIV_REQUIRES.

### 2. Feature generation (`generate_features_`)

**Source:** `_reference/micro_wake_word.cc::generate_features_` (~30 LOC).

**Goal:** feed N samples of PCM through `FrontendProcessSamples` and emit a single `int8_t[40]` feature vector. ESPHome processes one slice (480 samples = 30 ms) per call.

This is mostly verbatim — the only adaptation is removing ESPHome's reference-counted ring buffer (we pass the slice directly from `FeedPCM`'s slice loop).

### 3. Streaming model wrapper

**Source:** `_reference/streaming_model.cc::StreamingModel` and `WakeWordModel` subclass (~300 LOC).

**Goal:** wrap the TFLite-Micro interpreter so it caches the streaming state tensors across calls (the `previous_invocation_state_` pattern). Streaming wake-word models output one probability per slice, with state tensors that must persist between invocations.

**Simplifications for v0:**
- Single model only — drop the multi-model vector that ESPHome uses
- No VAD model
- No OTA-aware state listener
- No `enabled_` flag for runtime toggle (XiaoZhi's `Start`/`Stop` handles this at the adapter level)

**API:** the `MwwCore::FeedPCM()` shape stays the same — internal to `Impl`, hold one `StreamingModel` instance.

### 4. Sliding-window decision logic

**Source:** `_reference/micro_wake_word.cc::process_probabilities_` (~70 LOC).

**Goal:** maintain a sliding window of the last N probabilities, fire when the average exceeds the cutoff. N is `MwwConfig::sliding_window_size` (default 5 = ~150 ms of audio).

**Simplification:** ESPHome dispatches a `DetectionEvent` onto a FreeRTOS queue that the main loop processes. We can short-circuit and have `FeedPCM` return `true` immediately when the threshold is crossed — the adapter's `Feed` method then takes the input-buffer lock + fires the wake callback. That avoids the queue entirely.

### 5. Op resolver

**Source:** `_reference/streaming_model.cc::StreamingModel::load_model_` op registration (~20 LOC).

microWakeWord's MixedNet uses a curated subset of TFLite ops — DEPTHWISE_CONV_2D, CONV_2D, FULLY_CONNECTED, MUL, ADD, MEAN, LOGISTIC, QUANTIZE, DEQUANTIZE, MAX_POOL_2D, RESHAPE, STRIDED_SLICE, CONCATENATION, MAXIMUM, MINIMUM (full list in the reference). Use `MicroMutableOpResolver<N>` rather than `AllOpsResolver` to keep the firmware binary small.

## What NOT to port

- **`microphone::MicrophoneSource`** — XiaoZhi's `AudioCodec` plays that role and is passed through `Initialize()`.
- **`ring_buffer::RingBuffer`** — the adapter's `input_buffer_` (locked vector) replaces it.
- **`OTAStateListener`** — XiaoZhi has its own OTA pipeline; if the user OTA's the firmware mid-detection, the whole component lifecycles naturally.
- **`Trigger<std::string>`** — replaced by `std::function<void(const std::string&)>` from the WakeWord interface.
- **The Python codegen (`_reference/.../__init__.py`)** — that's ESPHome YAML-to-C++ codegen, not relevant.
- **The dedicated FreeRTOS inference task + `EventGroupHandle_t`** — the adapter does inline inference inside `Feed()`, matching XiaoZhi's `esp_wake_word.cc` pattern. If perf measurements later show this blocks the audio thread too long, port the task pattern as a v1 enhancement.

## Estimated effort

- Steps 1+2 (frontend wiring): ~2 hours, mostly mechanical
- Step 3 (streaming model wrapper): ~4 hours — requires understanding tflite-micro state-tensor caching
- Step 4 (sliding window): ~1 hour
- Step 5 (op resolver): ~30 min
- Hardware test on ESP32-S3-BOX-3: ~2 hours — flash, log inspection, real-mic wake test, FP/FN with hard-negative phrases

**Total: ~1 working day** for a competent embedded C++ engineer who has the ESP32-S3-BOX-3 + IDF environment ready.

## Testing checklist (post-port)

- [ ] Boot log shows `MwwCore: TFLM interpreter ready, model=<N> bytes, ops=<M>` with no `kTfLiteError`
- [ ] No allocation failures from the tensor arena (`AllocateTensors` returns ok with the configured arena size)
- [ ] Saying the wake phrase in front of the mic triggers `OnWakeWordDetected` callback within ~500 ms of the phrase end
- [ ] At least one of the hard-negative phrases the model was trained against (e.g. for greet: "hey there", "say hello") does NOT trigger
- [ ] The XiaoZhi LLM conversation engages after the wake — confirms the callback plumbing reached the application layer
- [ ] FP rate over 5 min of conversational ambient audio is in line with the held-out eval results

If the hardware test passes, bump the README status from "v0 stub" to "v0 functional" and tag a release.
