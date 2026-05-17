// SPDX-License-Identifier: Apache-2.0
//
// MwwCore — minimal TFLite-Micro wake-word inference core.
//
// Owns the TFLite interpreter, the audio frontend (spectrogram preprocessor),
// and the streaming probability buffer. Stateless from XiaoZhi's perspective:
// the caller (TfliteWakeWord adapter) feeds raw 16 kHz mono int16 PCM via
// FeedPCM() and gets a bool back when the sliding-window average exceeds
// the configured cutoff.
//
// Architecture mirrors ESPHome's micro_wake_word.cpp but stripped of the
// ESPHome-specific surface (Component lifecycle, microphone sources, OTA
// listener, automation triggers). The full ESPHome reference is preserved
// verbatim under src/_reference/ for the porting work — see PORTING_NOTES.md.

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
    uint8_t sliding_window_size = 5;      // number of 30 ms slices to avg

    // TFLite-Micro tensor arena. 32 KB fits all stock microWakeWord
    // MixedNet models. Bump for custom architectures.
    size_t tensor_arena_bytes = 32 * 1024;
};

class MwwCore {
public:
    MwwCore();
    ~MwwCore();

    // Initialize the TFLite interpreter + audio frontend. Returns false
    // on any allocation / op-resolution / model-corruption failure.
    bool Initialize(const MwwConfig& cfg);

    // Feed `n_samples` of 16 kHz mono int16 PCM. May process any number of
    // 30 ms feature slices internally. Returns true the FIRST time the
    // sliding-window average crosses `probability_cutoff_pct` during this
    // feed; the caller is expected to call Reset() after a positive
    // detection if it wants to keep detecting.
    bool FeedPCM(const int16_t* samples, size_t n_samples);

    // How many samples the model wants per slice. The adapter buffers up
    // to this count before each call to FeedPCM to keep the audio thread
    // bounded. Currently 480 samples (30 ms @ 16 kHz).
    size_t SamplesPerSlice() const;

    // Clear the streaming probability buffer + any frontend state. Call
    // after a positive detection (so we don't immediately re-fire on the
    // same audio window).
    void Reset();

private:
    // Forward-declared impl to keep tflite-micro headers out of this
    // public-ish header. The actual TFLite types are heavy and only
    // needed by mww_core.cc.
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace tflite_xz

#endif  // TFLITE_XZ_MWW_CORE_H
