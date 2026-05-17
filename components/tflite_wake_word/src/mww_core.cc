// SPDX-License-Identifier: Apache-2.0
//
// MwwCore implementation — full TFLite-Micro inference + spectrogram
// frontend. See mww_core.h header for the public API + design rationale.
// Heavily derived from ESPHome's micro_wake_word.cpp + streaming_model.cpp
// (Apache-2.0, preserved verbatim in src/_reference/).

#include "mww_core.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include <esp_heap_caps.h>
#include <esp_log.h>

#include <tensorflow/lite/core/c/common.h>
#include <tensorflow/lite/micro/micro_allocator.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_resource_variable.h>
#include <tensorflow/lite/schema/schema_generated.h>

#include "frontend.h"
#include "frontend_util.h"


namespace tflite_xz {

namespace {
constexpr const char* TAG = "MwwCore";

// All of these must match the microWakeWord training pipeline's preprocessor
// settings. They are NOT user-configurable — they are baked into every model
// produced by github.com/kahrendt/microWakeWord. See
// src/_reference/preprocessor_settings.h for the upstream-canonical values.
constexpr int kSampleRateHz = 16000;
constexpr uint8_t kFeatureSize = 40;       // mel bands per slice
constexpr uint8_t kFeatureDurationMs = 30; // each slice covers 30 ms of audio
constexpr float kFilterbankLowerBandLimit = 125.0f;
constexpr float kFilterbankUpperBandLimit = 7500.0f;
constexpr uint8_t kNoiseReductionSmoothingBits = 10;
constexpr float kNoiseReductionEvenSmoothing = 0.025f;
constexpr float kNoiseReductionOddSmoothing = 0.06f;
constexpr float kNoiseReductionMinSignalRemaining = 0.05f;
constexpr bool kPcanEnable = true;
constexpr float kPcanStrength = 0.95f;
constexpr float kPcanOffset = 80.0f;
constexpr uint8_t kPcanGainBits = 21;
constexpr bool kLogScaleEnable = true;
constexpr uint8_t kLogScaleShift = 6;

// Streaming model variable-tensor arena. Holds the persistent state tensors
// the streaming graph reads/writes between Invoke calls. ESPHome hardcodes
// the same 1024 bytes — sufficient for every microWakeWord MixedNet variant.
constexpr size_t kVarArenaSize = 1024;
constexpr uint8_t kVarArenaResourceVariableCount = 20;

// Number of ops referenced by the MixedNet streaming graph. Keep in sync
// with the AddXxx calls in RegisterStreamingOps below. Bump if a future
// model uses more (e.g. a CRNN variant); the MicroMutableOpResolver<N>
// template arg must match exactly or AllocateTensors() will fail.
constexpr size_t kOpResolverSlots = 20;

// PSRAM allocator. microWakeWord MixedNet models + tensor arenas don't fit
// in the ESP32-S3's 512 KB internal SRAM once the rest of XiaoZhi
// (LVGL display, WiFi, OPUS, ...) takes its share, so all of our heavy
// allocations go to PSRAM via heap_caps. PSRAM is mandatory — this is why
// the Kconfig gates on `SPIRAM`.
uint8_t* PsramAlloc(size_t bytes) {
    return static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, bytes,
                                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
}
void PsramFree(uint8_t* p) {
    if (p) heap_caps_free(p);
}

// Quantize a frontend int16 mel value to the int8 model input range.
// Lifted verbatim from ESPHome's generate_features_() — the scale constants
// are fixed by the microWakeWord training pipeline and must not be tweaked.
//   input = (((feature / 25.6) / 26.0) * 256) - 128
//         = (feature * 256 + 333) / 666 - 128
int8_t QuantizeFrontendValue(int16_t feature_value) {
    constexpr int32_t kValueScale = 256;
    constexpr int32_t kValueDiv = 666;  // 25.6 * 26.0 after rounding
    int32_t v = ((static_cast<int32_t>(feature_value) * kValueScale) +
                 (kValueDiv / 2)) / kValueDiv;
    v += INT8_MIN;
    if (v < INT8_MIN) v = INT8_MIN;
    if (v > INT8_MAX) v = INT8_MAX;
    return static_cast<int8_t>(v);
}

bool RegisterStreamingOps(
    tflite::MicroMutableOpResolver<kOpResolverSlots>& r) {
    // Op list mirrors src/_reference/streaming_model.cc::register_streaming_ops_.
    // Order is irrelevant; what matters is that every op the MixedNet graph
    // references is present. Adding too few → AllocateTensors fails at boot;
    // adding too many is fine but slightly inflates the firmware binary.
    if (r.AddCallOnce() != kTfLiteOk) return false;
    if (r.AddVarHandle() != kTfLiteOk) return false;
    if (r.AddReshape() != kTfLiteOk) return false;
    if (r.AddReadVariable() != kTfLiteOk) return false;
    if (r.AddStridedSlice() != kTfLiteOk) return false;
    if (r.AddConcatenation() != kTfLiteOk) return false;
    if (r.AddAssignVariable() != kTfLiteOk) return false;
    if (r.AddConv2D() != kTfLiteOk) return false;
    if (r.AddMul() != kTfLiteOk) return false;
    if (r.AddAdd() != kTfLiteOk) return false;
    if (r.AddMean() != kTfLiteOk) return false;
    if (r.AddFullyConnected() != kTfLiteOk) return false;
    if (r.AddLogistic() != kTfLiteOk) return false;
    if (r.AddQuantize() != kTfLiteOk) return false;
    if (r.AddDepthwiseConv2D() != kTfLiteOk) return false;
    if (r.AddAveragePool2D() != kTfLiteOk) return false;
    if (r.AddMaxPool2D() != kTfLiteOk) return false;
    if (r.AddPad() != kTfLiteOk) return false;
    if (r.AddPack() != kTfLiteOk) return false;
    if (r.AddSplitV() != kTfLiteOk) return false;
    return true;
}
}  // namespace


struct MwwCore::Impl {
    MwwConfig cfg{};
    bool initialized = false;

    // --- Audio frontend ---
    FrontendConfig frontend_config{};
    FrontendState frontend_state{};
    bool frontend_populated = false;

    // --- TFLite-Micro ---
    tflite::MicroMutableOpResolver<kOpResolverSlots> op_resolver;
    uint8_t* tensor_arena = nullptr;
    uint8_t* var_arena = nullptr;
    tflite::MicroAllocator* allocator = nullptr;
    tflite::MicroResourceVariables* mrv = nullptr;
    std::unique_ptr<tflite::MicroInterpreter> interpreter;

    // --- Streaming state ---
    uint8_t model_stride = 1;          // model's internal stride between Invokes
    uint8_t current_stride_step = 0;   // how many slices accumulated in the input
    int16_t ignore_windows = 0;        // negative during cooldown
    size_t last_n_index = 0;
    std::vector<uint8_t> recent_probs; // ring of last N probabilities
};


MwwCore::MwwCore() : impl_(new Impl()) {}

MwwCore::~MwwCore() {
    if (impl_) {
        impl_->interpreter.reset();
        if (impl_->frontend_populated) {
            FrontendFreeStateContents(&impl_->frontend_state);
        }
        PsramFree(impl_->tensor_arena);
        PsramFree(impl_->var_arena);
        delete impl_;
    }
}

bool MwwCore::Initialize(const MwwConfig& cfg) {
    if (cfg.model_data == nullptr || cfg.model_size == 0) {
        ESP_LOGE(TAG, "Initialize: missing embedded model (data=%p, size=%u)",
                 cfg.model_data, (unsigned)cfg.model_size);
        return false;
    }
    impl_->cfg = cfg;

    // 1. Audio frontend ------------------------------------------------------
    impl_->frontend_config.window.size_ms = kFeatureDurationMs;
    impl_->frontend_config.window.step_size_ms = cfg.feature_step_ms;
    impl_->frontend_config.filterbank.num_channels = kFeatureSize;
    impl_->frontend_config.filterbank.lower_band_limit = kFilterbankLowerBandLimit;
    impl_->frontend_config.filterbank.upper_band_limit = kFilterbankUpperBandLimit;
    impl_->frontend_config.noise_reduction.smoothing_bits = kNoiseReductionSmoothingBits;
    impl_->frontend_config.noise_reduction.even_smoothing = kNoiseReductionEvenSmoothing;
    impl_->frontend_config.noise_reduction.odd_smoothing = kNoiseReductionOddSmoothing;
    impl_->frontend_config.noise_reduction.min_signal_remaining = kNoiseReductionMinSignalRemaining;
    impl_->frontend_config.pcan_gain_control.enable_pcan = kPcanEnable ? 1 : 0;
    impl_->frontend_config.pcan_gain_control.strength = kPcanStrength;
    impl_->frontend_config.pcan_gain_control.offset = kPcanOffset;
    impl_->frontend_config.pcan_gain_control.gain_bits = kPcanGainBits;
    impl_->frontend_config.log_scale.enable_log = kLogScaleEnable ? 1 : 0;
    impl_->frontend_config.log_scale.scale_shift = kLogScaleShift;

    if (!FrontendPopulateState(&impl_->frontend_config, &impl_->frontend_state,
                               kSampleRateHz)) {
        ESP_LOGE(TAG, "FrontendPopulateState failed");
        return false;
    }
    impl_->frontend_populated = true;

    // 2. Op resolver ---------------------------------------------------------
    if (!RegisterStreamingOps(impl_->op_resolver)) {
        ESP_LOGE(TAG, "RegisterStreamingOps failed");
        return false;
    }

    // 3. Variable-tensor arena + MicroResourceVariables ----------------------
    impl_->var_arena = PsramAlloc(kVarArenaSize);
    if (impl_->var_arena == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate %u-byte variable arena in PSRAM",
                 (unsigned)kVarArenaSize);
        return false;
    }
    impl_->allocator = tflite::MicroAllocator::Create(impl_->var_arena,
                                                      kVarArenaSize);
    if (impl_->allocator == nullptr) {
        ESP_LOGE(TAG, "MicroAllocator::Create returned null");
        return false;
    }
    impl_->mrv = tflite::MicroResourceVariables::Create(
        impl_->allocator, kVarArenaResourceVariableCount);
    if (impl_->mrv == nullptr) {
        ESP_LOGE(TAG, "MicroResourceVariables::Create returned null");
        return false;
    }

    // 4. Tensor arena + interpreter -----------------------------------------
    impl_->tensor_arena = PsramAlloc(cfg.tensor_arena_bytes);
    if (impl_->tensor_arena == nullptr) {
        ESP_LOGE(TAG, "Failed to allocate %u-byte tensor arena in PSRAM",
                 (unsigned)cfg.tensor_arena_bytes);
        return false;
    }

    const tflite::Model* model = tflite::GetModel(cfg.model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema version %lu != expected %lu",
                 (unsigned long)model->version(),
                 (unsigned long)TFLITE_SCHEMA_VERSION);
        return false;
    }

    impl_->interpreter = std::make_unique<tflite::MicroInterpreter>(
        model, impl_->op_resolver, impl_->tensor_arena,
        cfg.tensor_arena_bytes, impl_->mrv);
    if (impl_->interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed — try bumping "
                      "CONFIG_TFLITE_WW_TENSOR_ARENA_KB");
        impl_->interpreter.reset();
        return false;
    }

    // 5. Validate input/output tensor shapes against microWakeWord contract --
    TfLiteTensor* input = impl_->interpreter->input(0);
    if (input->dims->size != 3 || input->dims->data[0] != 1 ||
        input->dims->data[2] != kFeatureSize) {
        ESP_LOGE(TAG, "Input tensor shape mismatch: got %dD [%d,%d,%d]; "
                      "expected [1, stride, %u]",
                 input->dims->size,
                 input->dims->size > 0 ? input->dims->data[0] : 0,
                 input->dims->size > 1 ? input->dims->data[1] : 0,
                 input->dims->size > 2 ? input->dims->data[2] : 0,
                 (unsigned)kFeatureSize);
        return false;
    }
    if (input->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "Input tensor is type %d; expected kTfLiteInt8",
                 input->type);
        return false;
    }
    impl_->model_stride = static_cast<uint8_t>(input->dims->data[1]);

    TfLiteTensor* output = impl_->interpreter->output(0);
    if (output->dims->size != 2 || output->dims->data[0] != 1 ||
        output->dims->data[1] != 1) {
        ESP_LOGE(TAG, "Output tensor shape mismatch: expected [1,1]");
        return false;
    }
    if (output->type != kTfLiteUInt8) {
        ESP_LOGE(TAG, "Output tensor is type %d; expected kTfLiteUInt8",
                 output->type);
        return false;
    }

    // 6. Streaming state ----------------------------------------------------
    impl_->recent_probs.assign(cfg.sliding_window_size, 0);
    impl_->ignore_windows = -static_cast<int16_t>(cfg.min_slices_before_detection);
    impl_->last_n_index = 0;
    impl_->current_stride_step = 0;

    impl_->initialized = true;
    ESP_LOGI(TAG,
             "ready: model=%u B, stride=%u, cutoff=%u%%, window=%u, arena=%u KB",
             (unsigned)cfg.model_size, impl_->model_stride,
             cfg.probability_cutoff_pct, cfg.sliding_window_size,
             (unsigned)(cfg.tensor_arena_bytes / 1024));
    return true;
}

size_t MwwCore::SamplesPerStep() const {
    if (!impl_ || !impl_->initialized) return 0;
    return (static_cast<size_t>(impl_->cfg.feature_step_ms) * kSampleRateHz) / 1000;
}

bool MwwCore::FeedPCM(const int16_t* samples, size_t n_samples) {
    if (!impl_ || !impl_->initialized || samples == nullptr) return false;

    size_t processed = 0;
    FrontendOutput out = FrontendProcessSamples(
        &impl_->frontend_state,
        const_cast<int16_t*>(samples),   // FrontendProcessSamples takes non-const
        n_samples, &processed);
    (void)processed;  // frontend retains any leftover internally

    // FrontendProcessSamples returns either {NULL, 0} (not enough samples
    // accumulated yet to fill a 30 ms window — happens during the first
    // 1-3 calls while the window warms up) or {values, kFeatureSize=40}
    // representing one new feature slice. It is NOT a count of slices.
    if (out.size == 0 || out.values == nullptr) {
        return false;
    }

    TfLiteTensor* input = impl_->interpreter->input(0);
    int8_t* input_data = tflite::GetTensorData<int8_t>(input);

    // Place the new slice at the current stride position. The model's input
    // tensor is shaped [1, model_stride, 40]; we fill it slice-by-slice
    // and Invoke when a full window's worth has accumulated.
    int8_t* slot = input_data + kFeatureSize * impl_->current_stride_step;
    const size_t bands = std::min<size_t>(out.size, kFeatureSize);
    for (size_t k = 0; k < bands; ++k) {
        slot[k] = QuantizeFrontendValue(out.values[k]);
    }
    ++impl_->current_stride_step;

    if (impl_->current_stride_step < impl_->model_stride) {
        return false;  // still accumulating
    }
    impl_->current_stride_step = 0;

    if (impl_->interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGW(TAG, "Invoke failed");
        return false;
    }
    TfLiteTensor* output = impl_->interpreter->output(0);
    const uint8_t prob = output->data.uint8[0];

    impl_->last_n_index =
        (impl_->last_n_index + 1) % impl_->cfg.sliding_window_size;
    impl_->recent_probs[impl_->last_n_index] = prob;

    // Cool-off counter: only advance toward 0 while we're below the cutoff.
    // If we're above cutoff while still in cooldown, the counter stays put
    // — once it reaches 0 the next above-cutoff slice can fire.
    const uint8_t cutoff_q = static_cast<uint8_t>(
        (255u * impl_->cfg.probability_cutoff_pct) / 100u);
    if (prob < cutoff_q) {
        impl_->ignore_windows =
            std::min<int16_t>(impl_->ignore_windows + 1, 0);
    }

    // Detection check — only fires after cooldown expired AND the sliding
    // window average exceeds the cutoff.
    if (impl_->ignore_windows < 0) return false;

    uint32_t sum = 0;
    for (uint8_t p : impl_->recent_probs) sum += p;
    const uint32_t threshold =
        static_cast<uint32_t>(cutoff_q) * impl_->cfg.sliding_window_size;
    if (sum > threshold) {
        // FIRE. The adapter is expected to call Reset() before the next
        // Feed cycle if it wants to continue detection.
        impl_->ignore_windows =
            -static_cast<int16_t>(impl_->cfg.min_slices_before_detection);
        return true;
    }
    return false;
}

void MwwCore::Reset() {
    if (!impl_ || !impl_->initialized) return;
    std::fill(impl_->recent_probs.begin(), impl_->recent_probs.end(),
              static_cast<uint8_t>(0));
    impl_->ignore_windows =
        -static_cast<int16_t>(impl_->cfg.min_slices_before_detection);
    impl_->last_n_index = 0;
    impl_->current_stride_step = 0;
    // Frontend state is intentionally NOT reset — preserves the noise
    // reduction + PCAN gain control's adaptive state across detections.
}

}  // namespace tflite_xz
