// SPDX-License-Identifier: Apache-2.0
//
// TfliteWakeWord — XiaoZhi WakeWord backend that delegates inference to
// MwwCore. Mirrors the public surface of EspWakeWord but uses an embedded
// .tflite model instead of an esp-sr WakeNet .bin.

#include "tflite_wake_word.h"

#include <esp_log.h>
#include <sdkconfig.h>

#include <algorithm>
#include <cstring>

#include "mww_core.h"
#include "embedded_model_symbol.h"  // generated: TFLITE_WW_MODEL_SYMBOL_*

namespace {
constexpr const char* TAG = "TfliteWakeWord";

// CMake's EMBED_FILES generates these extern symbols at link time.
// The names are mangled from the source filename — embedded_model_symbol.h
// defines the macros TFLITE_WW_MODEL_SYMBOL_START / _END that expand to the
// correct symbol names so we don't have to hardcode the filename here.
extern "C" {
extern const uint8_t TFLITE_WW_MODEL_SYMBOL_START[] asm(
    TFLITE_WW_MODEL_SYMBOL_START_NAME);
extern const uint8_t TFLITE_WW_MODEL_SYMBOL_END[] asm(
    TFLITE_WW_MODEL_SYMBOL_END_NAME);
}

}  // namespace


TfliteWakeWord::TfliteWakeWord() = default;
TfliteWakeWord::~TfliteWakeWord() = default;

bool TfliteWakeWord::Initialize(AudioCodec* codec, srmodel_list_t* /*models_list*/) {
    codec_ = codec;
    core_ = std::make_unique<tflite_xz::MwwCore>();

    tflite_xz::MwwConfig cfg;
    cfg.model_data = TFLITE_WW_MODEL_SYMBOL_START;
    cfg.model_size = static_cast<size_t>(
        TFLITE_WW_MODEL_SYMBOL_END - TFLITE_WW_MODEL_SYMBOL_START);
    cfg.probability_cutoff_pct =
        static_cast<uint8_t>(CONFIG_TFLITE_WW_PROBABILITY_CUTOFF);
    cfg.sliding_window_size =
        static_cast<uint8_t>(CONFIG_TFLITE_WW_SLIDING_WINDOW_SIZE);
    cfg.tensor_arena_bytes =
        static_cast<size_t>(CONFIG_TFLITE_WW_TENSOR_ARENA_KB) * 1024;

    if (!core_->Initialize(cfg)) {
        ESP_LOGE(TAG, "MwwCore::Initialize failed");
        core_.reset();
        return false;
    }

    last_detected_wake_word_ = CONFIG_TFLITE_WW_WAKE_WORD_LABEL;
    ESP_LOGI(TAG,
             "TfliteWakeWord ready — model=\"%s\" label=\"%s\" cutoff=%d%% window=%d",
             CONFIG_TFLITE_WW_MODEL_NAME, CONFIG_TFLITE_WW_WAKE_WORD_LABEL,
             CONFIG_TFLITE_WW_PROBABILITY_CUTOFF,
             CONFIG_TFLITE_WW_SLIDING_WINDOW_SIZE);
    return true;
}

void TfliteWakeWord::OnWakeWordDetected(
    std::function<void(const std::string& wake_word)> callback) {
    wake_word_detected_callback_ = std::move(callback);
}

void TfliteWakeWord::Start() { running_ = true; }

void TfliteWakeWord::Stop() {
    running_ = false;
    std::lock_guard<std::mutex> lock(input_buffer_mutex_);
    input_buffer_.clear();
    if (core_) core_->Reset();
}

void TfliteWakeWord::Feed(const std::vector<int16_t>& data) {
    if (!core_) return;

    std::lock_guard<std::mutex> lock(input_buffer_mutex_);
    // Check running inside the lock to avoid a TOCTOU with Stop() — same
    // pattern as EspWakeWord::Feed.
    if (!running_) return;

    // Stereo→mono: drop the right channel. Matches EspWakeWord::Feed.
    // The model is trained on a single far-field channel.
    if (codec_ != nullptr && codec_->input_channels() == 2) {
        input_buffer_.reserve(input_buffer_.size() + data.size() / 2);
        for (size_t i = 0; i < data.size(); i += 2) {
            input_buffer_.push_back(data[i]);
        }
    } else {
        input_buffer_.insert(input_buffer_.end(), data.begin(), data.end());
    }

    const size_t slice = core_->SamplesPerSlice();
    while (input_buffer_.size() >= slice) {
        const bool fired = core_->FeedPCM(input_buffer_.data(), slice);
        // Erase the consumed prefix even if we fired — keeps the buffer
        // bounded and matches EspWakeWord's drain pattern.
        input_buffer_.erase(input_buffer_.begin(),
                            input_buffer_.begin() + slice);
        if (fired) {
            running_ = false;
            input_buffer_.clear();
            if (wake_word_detected_callback_) {
                wake_word_detected_callback_(last_detected_wake_word_);
            }
            break;
        }
    }
}

size_t TfliteWakeWord::GetFeedSize() {
    return core_ ? core_->SamplesPerSlice() : 0;
}

// Cloud-handoff Opus encoding: no-op for v0, matching EspWakeWord.
// The on-device wake decision is authoritative; XiaoZhi's cloud LLM gets
// the post-wake audio from the normal capture pipeline. The AFE backend
// is the one that does pre-wake audio buffering for cloud verification.
void TfliteWakeWord::EncodeWakeWordData() {}
bool TfliteWakeWord::GetWakeWordOpus(std::vector<uint8_t>& /*opus*/) {
    return false;
}
