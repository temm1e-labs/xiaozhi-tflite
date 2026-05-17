// SPDX-License-Identifier: Apache-2.0
//
// MwwCore — TFLite-Micro wake-word inference core.
//
// Owns the TFLite interpreter, the audio frontend (spectrogram preprocessor),
// and the streaming probability buffer. Stateless from XiaoZhi's perspective:
// the caller (TfliteWakeWord adapter) feeds raw 16 kHz mono int16 PCM via
// FeedPCM() and gets a bool back when the sliding-window average exceeds
// the configured cutoff.
//
// Architecture mirrors ESPHome's micro_wake_word.cpp + streaming_model.cpp
// (Apache-2.0, src/_reference/) but stripped of:
//   - ESPHome Component lifecycle (setup/loop/dump_config)
//   - microphone::MicrophoneSource (the adapter pushes PCM directly)
//   - ring_buffer / event_group / queue / inference_task (inline processing
//     inside FeedPCM, matching XiaoZhi's esp_wake_word.cc pattern)
//   - OTA state listener (XiaoZhi handles OTA at its own layer)
//   - automation::Trigger (replaced by the WakeWord callback at the adapter)
//   - multi-model support + VAD (single-model only for v0)
//   - HomeAssistant preference persistence (XiaoZhi enable/disable is
//     stateless via Start/Stop on the adapter)

#ifndef TFLITE_XZ_MWW_CORE_H
#define TFLITE_XZ_MWW_CORE_H

#include <cstddef>
#include <cstdint>

namespace tflite_xz {

struct MwwConfig {
    // Pointer to the embedded .tflite blob and its byte length. Resolved
    // by the adapter from CMake-injected EMBED_FILES symbols.
    const uint8_t* model_data = nullptr;
    size_t model_size = 0;

    // Detection thresholds. Defaults match ESPHome.
    uint8_t probability_cutoff_pct = 85;  // 1-100
    uint8_t sliding_window_size = 5;      // number of streaming slices to avg

    // TFLite-Micro tensor arena. 32 KB fits all stock microWakeWord
    // MixedNet models. Bump for custom architectures.
    size_t tensor_arena_bytes = 32 * 1024;

    // Feature-extraction step. The audio frontend emits one int8[40] feature
    // slice every `feature_step_ms` of input audio (each slice represents a
    // 30 ms window of audio — the window slides forward by step_ms each call).
    // 10 ms is the microWakeWord training default and matches every model
    // produced by the kahrendt/microWakeWord pipeline.
    uint8_t feature_step_ms = 10;

    // How many consecutive slices below the cutoff are required after a
    // detection before another detection can fire. Default 100 = ~1 s of
    // cooldown at step=10ms, prevents duplicate fires on the same utterance.
    uint16_t min_slices_before_detection = 100;
};

class MwwCore {
public:
    MwwCore();
    ~MwwCore();

    // Initialize the TFLite interpreter + audio frontend. Returns false on
    // any allocation / op-resolution / model-corruption failure. Always
    // safe to destroy regardless of return value.
    bool Initialize(const MwwConfig& cfg);

    // Feed `n_samples` of 16 kHz mono int16 PCM. The adapter is expected to
    // call this with EXACTLY `SamplesPerStep()` samples per call (160 for
    // the default 10 ms step). Returns true the first time a wake event
    // crosses the threshold during this call.
    bool FeedPCM(const int16_t* samples, size_t n_samples);

    // How many samples the core wants per FeedPCM call. The adapter buffers
    // PCM up to this count to bound each call's work. Currently
    // `cfg.feature_step_ms * 16` (e.g. 160 for the default 10 ms step).
    size_t SamplesPerStep() const;

    // Clear the streaming probability buffer + cooldown counter. Called by
    // the adapter after a positive detection so the next utterance is fresh.
    void Reset();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace tflite_xz

#endif  // TFLITE_XZ_MWW_CORE_H
