// Deployment configuration for VLMAmbaFwk (SmolVLM-256M on an Amba CV board).
// Template: everything here must match how the three flexibins were compiled from
//   onnx/vision_encoder.onnx, onnx/embed_tokens.onnx, onnx/decoder_model_merged.onnx
#pragma once
#include <cstddef>
#include <cstdint>

#include "cb_amba_wrapper.h"  // provides afi::Flexidag_io_memblk_t and the flexi object / config types

namespace vlm_amba {

// Set these two to the types of CBAmbaFwk::m_flexiObj and CBAmbaFwk::flexi_cfg.
using FlexiObj_t = afi::AmbaFlexi;     // TODO: replace
using FlexiCfg_t = afi::AmbaFlexiCfg;  // TODO: replace

// Custom flexibin paths (override at run time with SetPaths() or the VLM_FLEXIBIN_* env vars).
inline constexpr const char* kVisionFlexibinPath  = "/mnt/sd/vlm/vision_encoder.flexibin";
inline constexpr const char* kEmbedFlexibinPath   = "/mnt/sd/vlm/embed_tokens.flexibin";
inline constexpr const char* kDecoderFlexibinPath = "/mnt/sd/vlm/decoder_model_merged.flexibin";
inline constexpr const char* kTokenizerJsonPath   = "/mnt/sd/vlm/tokenizer.json";

// SmolVLM-256M-Instruct geometry
inline constexpr int kImageSize   = 512;
inline constexpr int kImageTokens = 64;
inline constexpr int kHidden      = 576;
inline constexpr int kVocab       = 49280;
inline constexpr int kLayers      = 30;
inline constexpr int kKvHeads     = 3;
inline constexpr int kHeadDim     = 64;

// The decoder flexibin is one static graph: 1 token per run, fixed KV window.
//   past_key_values.* [1,kKvHeads,kMaxPast,kHeadDim]   attention_mask [1,kMaxPast+1]
// Prompt (~82 tokens) + generated tokens must fit in kMaxPast.
inline constexpr int kMaxPast = 256;

// true : present.* is the full cache [1,kKvHeads,kMaxPast+1,kHeadDim] (what the ONNX graph emits)
// false: present.* only holds the new token [1,kKvHeads,1,kHeadDim]
inline constexpr bool kPresentIsFullCache = true;

// Flexibin tensor dtypes (see input_bin_images_amba/README.md)
using TokenIdT = int64_t;  // int64 / int32 / uint16
using MaskT    = int64_t;  // int64 / int8
using PosT     = int64_t;  // int64 / int8 (int8 only valid while position <= 127)

// Tensor order inside each flexibin (verify against the flexibin shapes json)
inline constexpr uint32_t kVisIn_Pixels = 0U;        // float32 [1,1,3,512,512]
inline constexpr uint32_t kVisIn_PixelMask = 1U;     // bool    [1,1,512,512], all ones
inline constexpr uint32_t kVisOut_Features = 0U;     // float32 [1,64,576]

inline constexpr uint32_t kEmbIn_Ids = 0U;           // [1,1]
inline constexpr uint32_t kEmbOut_Embeds = 0U;       // float32 [1,1,576]

inline constexpr uint32_t kDecIn_Embeds = 0U;        // float32 [1,1,576]
inline constexpr uint32_t kDecIn_Mask = 1U;          // [1,kMaxPast+1]
inline constexpr uint32_t kDecIn_Pos = 2U;           // [1,1]
inline constexpr uint32_t kDecIn_PastBase = 3U;      // past_key_values.<L>.key = base+2L, .value = base+2L+1
inline constexpr uint32_t kDecOut_Logits = 0U;       // float32 [1,1,kVocab]
inline constexpr uint32_t kDecOut_PresentBase = 1U;  // present.<L>.key = base+2L, .value = base+2L+1

inline constexpr const char* kImageTokenText = "<image>";
inline constexpr const char* kStopTokenText = "<end_of_utterance>";

}  // namespace vlm_amba
