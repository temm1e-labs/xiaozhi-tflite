# ESP-IDF component registration for tflite_wake_word.
#
# Drop this component into XiaoZhi's `components/` directory (either as a
# git submodule or via `scripts/apply.sh` which symlinks it in). The
# component is gated by CONFIG_USE_TFLITE_WAKE_WORD — when not selected,
# nothing here gets compiled.

if(NOT CONFIG_USE_TFLITE_WAKE_WORD)
    # Register an empty component so the build system still sees us when
    # the feature is off. This avoids "component not found" warnings when
    # the upstream patch references our public header in conditional code.
    idf_component_register(SRCS "" INCLUDE_DIRS "include")
    return()
endif()

# Resolve the embedded model path. Default is models/<TFLITE_WW_MODEL_NAME>.tflite.
# Users override either via Kconfig (TFLITE_WW_MODEL_NAME) or by replacing
# the file at models/<name>.tflite directly.
set(MODEL_NAME "${CONFIG_TFLITE_WW_MODEL_NAME}")
set(MODEL_PATH "${CMAKE_CURRENT_LIST_DIR}/models/${MODEL_NAME}.tflite")

if(NOT EXISTS "${MODEL_PATH}")
    message(WARNING
        "tflite_wake_word: model not found at ${MODEL_PATH}. "
        "Place your .tflite there or change CONFIG_TFLITE_WW_MODEL_NAME. "
        "Build will succeed but the firmware will fail to load the model at runtime."
    )
endif()

idf_component_register(
    SRCS
        "src/tflite_wake_word.cc"
        "src/mww_core.cc"
    INCLUDE_DIRS
        "include"
    PRIV_INCLUDE_DIRS
        "src"
    REQUIRES
        # Public: anything that includes tflite_wake_word.h needs these
        audio_codec
    PRIV_REQUIRES
        # Private: only mww_core/tflite_wake_word.cc need these
        esp-tflite-micro
        esp_timer
        log
    EMBED_FILES
        "${MODEL_PATH}"
)

# Embedding generates symbols like `_binary_<basename>_tflite_start/end`.
# Stash the basename in a header so mww_core.cc can extern-declare them.
configure_file(
    "${CMAKE_CURRENT_LIST_DIR}/cmake/embedded_model_symbol.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/embedded_model_symbol.h"
    @ONLY
)
target_include_directories(${COMPONENT_LIB} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
