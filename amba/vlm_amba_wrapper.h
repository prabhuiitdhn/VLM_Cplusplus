#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/image.hpp"
#include "core/tokenizer.hpp"
#include "vlm_amba_cfg.h"

// Runs SmolVLM on an Amba board from three pre-built flexibins (vision encoder, token embedding, merged decoder).
// Tokenizer, prompt building and image preprocessing reuse the host code in src/core.
class VLMAmbaFwk
{
public:
    /** Optional: override the default flexibin / tokenizer paths before VLM_AmbaInit(). Empty string keeps the default. */
    void SetPaths(const std::string &vision, const std::string &embed, const std::string &decoder, const std::string &tokenizerJson);

    /** Loads the three flexibins and the tokenizer. Returns 0 on success. */
    uint32_t VLM_AmbaInit();

    /** One image + question: vision -> prefill -> greedy decode. Returns 0 on success. */
    uint32_t VLM_Amba_Main(const vlm::ImageU8 &image, const std::string &question, int maxNewTokens = 64);

    const std::string &GetText() const { return m_text; }
    const std::vector<int64_t> &GetTokenIds() const { return m_outIds; }

private:
    uint32_t InitOne(vlm_amba::FlexiObj_t &obj, vlm_amba::FlexiCfg_t &cfg, const std::string &path, const char *name);
    uint32_t RunVision(const vlm::ImageU8 &image);
    uint32_t EmbedToken(int64_t id, float *dst);
    uint32_t DecoderStep(const float *embed, int64_t position, int64_t pastLen, const float **logits);
    void ResetKv();
    void UpdateKv();

    vlm_amba::FlexiObj_t m_visionObj;
    vlm_amba::FlexiObj_t m_embedObj;
    vlm_amba::FlexiObj_t m_decoderObj;
    vlm_amba::FlexiCfg_t m_visionCfg;
    vlm_amba::FlexiCfg_t m_embedCfg;
    vlm_amba::FlexiCfg_t m_decoderCfg;

    std::string m_visionPath{vlm_amba::kVisionFlexibinPath};
    std::string m_embedPath{vlm_amba::kEmbedFlexibinPath};
    std::string m_decoderPath{vlm_amba::kDecoderFlexibinPath};
    std::string m_tokenizerPath{vlm_amba::kTokenizerJsonPath};

    vlm::VlmConfig m_cfg;
    vlm::Tokenizer m_tok;
    bool m_tokReady{false};
    int64_t m_imageTokenId{-1};
    int64_t m_stopTokenId{-1};

    std::vector<float> m_features;  // [kImageTokens * kHidden]
    std::string m_text;
    std::vector<int64_t> m_outIds;
};
