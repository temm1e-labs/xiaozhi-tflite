// SPDX-License-Identifier: Apache-2.0
//
// TFLite-Micro wake-word backend for XiaoZhi.
//
// Drop-in alternative to esp_wake_word.{h,cc} (ESP-SR WakeNet) and
// custom_wake_word.{h,cc} (ESP-SR MultiNet). Loads an INT8 .tflite model
// produced by the microWakeWord training pipeline
// (https://github.com/kahrendt/microWakeWord), runs streaming MixedNet
// inference on raw 16 kHz mono PCM, and fires XiaoZhi's wake callback when
// a sliding-window probability exceeds the configured cutoff.
//
// Wiring (in upstream XiaoZhi):
//   main/audio/audio_service.cc
//     #elif defined(CONFIG_USE_TFLITE_WAKE_WORD)
//         wake_word_ = std::make_unique<TfliteWakeWord>();
//
// Model is bundled into the firmware binary via EMBED_FILES in
// components/tflite_wake_word/CMakeLists.txt — see README.md for the swap
// procedure. The model symbol is named `_binary_<name>_tflite_start/end`
// at link time; we resolve it at runtime via the extern declarations
// below.

#ifndef TFLITE_WAKE_WORD_H
#define TFLITE_WAKE_WORD_H

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "audio_codec.h"   // XiaoZhi: codec->input_channels(), sample_rate
#include "wake_word.h"     // XiaoZhi: the WakeWord interface we implement

// Forward declaration to keep tflite-micro out of XiaoZhi's public header
// graph. Real type lives in src/mww_core.h.
namespace tflite_xz { class MwwCore; }

// Forward declare the esp-sr type so the Initialize signature matches
// the base interface without dragging model_path.h into this header.
struct srmodel_list_s;
typedef struct srmodel_list_s srmodel_list_t;


class TfliteWakeWord : public WakeWord {
public:
    TfliteWakeWord();
    ~TfliteWakeWord() override;

    // models_list is from esp-sr; we ignore it. The TFLite model is
    // resolved from the EMBED_FILES symbols at compile time.
    bool Initialize(AudioCodec* codec, srmodel_list_t* models_list) override;

    void Feed(const std::vector<int16_t>& data) override;
    void OnWakeWordDetected(
        std::function<void(const std::string& wake_word)> callback) override;
    void Start() override;
    void Stop() override;
    size_t GetFeedSize() override;

    // Opus encoding for cloud handoff is currently a no-op, matching
    // EspWakeWord's behavior. The AFE backend is the one that does cloud
    // verification; TFLite is on-device-only for v0.
    void EncodeWakeWordData() override;
    bool GetWakeWordOpus(std::vector<uint8_t>& opus) override;

    const std::string& GetLastDetectedWakeWord() const override {
        return last_detected_wake_word_;
    }

private:
    std::unique_ptr<tflite_xz::MwwCore> core_;
    AudioCodec* codec_ = nullptr;
    std::atomic<bool> running_{false};

    std::function<void(const std::string&)> wake_word_detected_callback_;
    std::string last_detected_wake_word_;

    std::vector<int16_t> input_buffer_;
    std::mutex input_buffer_mutex_;
};

#endif  // TFLITE_WAKE_WORD_H
