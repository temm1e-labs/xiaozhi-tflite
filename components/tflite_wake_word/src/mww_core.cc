// SPDX-License-Identifier: Apache-2.0
//
// MwwCore implementation — TFLite-Micro inference + audio frontend.
//
// STATUS: SKELETON (v0). The TFLite invocation path is stubbed and currently
// returns "no detection" for all inputs. The skeleton is structured so the
// adapter (tflite_wake_word.cc) and the full XiaoZhi integration (Kconfig +
// audio_service.cc patch + CMakeLists.txt) can be exercised end-to-end on
// hardware before the inference port is filled in.
//
// PORTING NEXT STEPS (see src/_reference/ for upstream code):
//   1. Port FrontendConfig + FrontendState setup from
//      _reference/micro_wake_word.cc::setup() — uses TFLM's frontend.h.
//   2. Port generate_features_() — feeds PCM through the frontend, emits
//      the int8 40-band feature vector per 30 ms slice.
//   3. Port StreamingModel::perform_streaming_inference from
//      _reference/streaming_model.cc — wraps the TFLite interpreter and
//      caches the streaming state tensors across invocations.
//   4. Port the sliding-window probability buffer + decision logic from
//      _reference/micro_wake_word.cc::process_probabilities_().
//
// Each step is independent; the skeleton's public API will not change.

#include "mww_core.h"

#include <esp_log.h>

namespace tflite_xz {

namespace {
constexpr const char* TAG = "MwwCore";

// 30 ms @ 16 kHz = 480 samples per slice. Matches PREPROCESSOR_FEATURE_SIZE's
// FEATURE_DURATION_MS in ESPHome's preprocessor_settings.h.
constexpr size_t kSampleRateHz = 16000;
constexpr size_t kFeatureDurationMs = 30;
constexpr size_t kSamplesPerSlice =
    (kSampleRateHz * kFeatureDurationMs) / 1000;  // 480
}  // namespace

struct MwwCore::Impl {
    MwwConfig cfg{};
    bool initialized = false;

    // TODO(porting): TFLite-Micro interpreter, op resolver, tensor arena,
    // FrontendConfig, FrontendState, streaming probability deque, etc.
    // See _reference/streaming_model.h for the field layout we'll port.
};

MwwCore::MwwCore() : impl_(new Impl()) {}

MwwCore::~MwwCore() {
    // TODO(porting): tear down interpreter + free tensor arena
    delete impl_;
}

bool MwwCore::Initialize(const MwwConfig& cfg) {
    if (cfg.model_data == nullptr || cfg.model_size == 0) {
        ESP_LOGE(TAG, "Initialize: missing embedded model (data=%p, size=%u)",
                 cfg.model_data, (unsigned)cfg.model_size);
        return false;
    }

    impl_->cfg = cfg;
    impl_->initialized = true;

    ESP_LOGI(TAG,
             "MwwCore stub initialized: model=%u bytes, cutoff=%u%%, "
             "window=%u, arena=%u KB — INFERENCE NOT YET PORTED, no detections "
             "will fire (see PORTING_NEXT_STEPS in mww_core.cc)",
             (unsigned)cfg.model_size, cfg.probability_cutoff_pct,
             cfg.sliding_window_size,
             (unsigned)(cfg.tensor_arena_bytes / 1024));

    return true;
}

bool MwwCore::FeedPCM(const int16_t* /*samples*/, size_t /*n_samples*/) {
    if (!impl_->initialized) return false;
    // TODO(porting): accumulate into slice buffer, run frontend per 30 ms
    // slice, run TFLite interpreter per slice, push probability into sliding
    // window, return true on first crossing of cutoff.
    return false;
}

size_t MwwCore::SamplesPerSlice() const { return kSamplesPerSlice; }

void MwwCore::Reset() {
    // TODO(porting): clear frontend state + sliding-window buffer
}

}  // namespace tflite_xz
