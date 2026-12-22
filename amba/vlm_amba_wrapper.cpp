/*
 * VLMAmbaFwk - SmolVLM-256M on an Amba CV board, run from pre-built flexibins.
 *
 * INPUTS (all produced offline, paths are custom and set in vlm_amba_cfg.h / SetPaths() / env vars)
 *   - vision_encoder.flexibin        <- onnx/vision_encoder.onnx
 *   - embed_tokens.flexibin          <- onnx/embed_tokens.onnx
 *   - decoder_model_merged.flexibin  <- onnx/decoder_model_merged.onnx
 *   - tokenizer.json                 (host tokenizer, runs on the CPU)
 *
 * STEP-BY-STEP WORKFLOW
 *
 *  A) VLM_AmbaInit()  - once at start-up
 *     1. Resolve the paths: compiled-in default -> SetPaths() -> VLM_FLEXIBIN_* env vars (env wins).
 *     2. InitOne() for each flexibin: fill the flexi config (flexibin_path, comp_name, batch = 1,
 *        alloc_input = true) and call AmbaFlexiInit(). This loads the flexibin into the flexidag
 *        and allocates its input/output CMA buffers. Done 3 times (vision, embed, decoder).
 *     3. Load tokenizer.json and look up the ids of "<image>" and "<end_of_utterance>".
 *
 *  B) VLM_Amba_Main(image, question)  - once per image + question
 *     1. RunVision():  RGB image -> resize 512x512, normalise, CHW float (CPU)
 *                      -> memcpy into the vision flexibin input buffer (+ all-ones pixel mask)
 *                      -> AmbaFlexiRun() -> read image_features [64 x 576] from the output buffer.
 *     2. Build the prompt text and tokenize it (CPU). The prompt holds 64 "<image>" placeholders.
 *     3. ResetKv(): zero the KV-cache window held in the decoder input buffers.
 *     4. Prefill - loop over every prompt token i:
 *          - "<image>" token : embedding = next row of image_features (no flexidag run)
 *          - other token     : EmbedToken() -> embed flexibin gives a [576] embedding
 *          - DecoderStep()   : decoder flexibin consumes (embedding, attention_mask, position_ids,
 *                              past_key_values.*) and produces (logits, present.*);
 *                              UpdateKv() then copies present.* back into past_key_values.* inputs.
 *        The logits of the last prompt token give the first answer token.
 *     5. Decode - greedy argmax over the logits -> token id; then repeat
 *          EmbedToken(next) -> DecoderStep() -> argmax
 *        until "<end_of_utterance>" or maxNewTokens.
 *     6. Detokenize the generated ids to text (CPU); read it with GetText().
 *
 *  The decoder flexibin is static-shape: one token per run with a fixed KV window of kMaxPast slots,
 *  left-padded (unused slots are zero and masked out by attention_mask).
 *
 * Return value convention: 0 = success, anything else is an Amba error code or one of the local codes
 * (1 init/tokenizer, 2 prompt too long, 3 too many <image> tokens, 4 no logits).
 */
#include "vlm_amba_wrapper.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "core/prompt.hpp"

namespace
{
// Returns the env var `name` if set and non-empty, otherwise `fallback`. The result is kept in `store`
// so the returned pointer stays valid.
const char *EnvOr(const char *name, const std::string &fallback, std::string &store)
{
    const char *v = std::getenv(name);
    store = (v != nullptr && v[0] != '\0') ? std::string(v) : fallback;
    return store.c_str();
}
}  // namespace

void VLMAmbaFwk::SetPaths(const std::string &vision, const std::string &embed, const std::string &decoder, const std::string &tokenizerJson)
{
    if (!vision.empty()) { m_visionPath = vision; }
    if (!embed.empty()) { m_embedPath = embed; }
    if (!decoder.empty()) { m_decoderPath = decoder; }
    if (!tokenizerJson.empty()) { m_tokenizerPath = tokenizerJson; }
}

// Loads one flexibin into its own flexidag object and allocates its in/out CMA buffers.
uint32_t VLMAmbaFwk::InitOne(vlm_amba::FlexiObj_t &obj, vlm_amba::FlexiCfg_t &cfg, const std::string &path, const char *name)
{
    cfg.batchSize_requested = 1U;
    cfg.alloc_input = true;  // inputs are copied into flexidag-owned CMA buffers
    cfg.flexibin_path = path.c_str();  // path string is a class member, so it outlives the call
    cfg.comp_name = const_cast<char *>(name);
    return obj.AmbaFlexiInit(&cfg);
}

// Step A: load the three flexibins and the tokenizer.
uint32_t VLMAmbaFwk::VLM_AmbaInit()
{
    // A1: env vars (if set) override SetPaths() / the compiled-in default paths
    std::string tmp;
    m_visionPath = EnvOr("VLM_FLEXIBIN_VISION", m_visionPath, tmp);
    m_embedPath = EnvOr("VLM_FLEXIBIN_EMBED", m_embedPath, tmp);
    m_decoderPath = EnvOr("VLM_FLEXIBIN_DECODER", m_decoderPath, tmp);
    m_tokenizerPath = EnvOr("VLM_TOKENIZER_JSON", m_tokenizerPath, tmp);

    // A2: load vision -> embed -> decoder flexibins; stop at the first failure
    uint32_t Rval = InitOne(m_visionObj, m_visionCfg, m_visionPath, "vlm_vision_encoder");
    if (Rval == 0U) { Rval = InitOne(m_embedObj, m_embedCfg, m_embedPath, "vlm_embed_tokens"); }
    if (Rval == 0U) { Rval = InitOne(m_decoderObj, m_decoderCfg, m_decoderPath, "vlm_decoder_merged"); }

    // A3: tokenizer (CPU) and the two special token ids the pipeline needs
    if (Rval == 0U)
    {
        m_tok = vlm::Tokenizer::from_file(m_tokenizerPath);
        m_tokReady = true;
        m_imageTokenId = m_tok.token_to_id(vlm_amba::kImageTokenText);
        m_stopTokenId = m_tok.token_to_id(vlm_amba::kStopTokenText);
        m_cfg.image_seq_len = vlm_amba::kImageTokens;
        m_features.assign(static_cast<size_t>(vlm_amba::kImageTokens) * vlm_amba::kHidden, 0.0F);
        if ((m_imageTokenId < 0) || (m_stopTokenId < 0)) { Rval = 1U; }
    }
    return Rval;
}

// B1: image -> image_features [kImageTokens x kHidden] via the vision flexibin.
uint32_t VLMAmbaFwk::RunVision(const vlm::ImageU8 &image)
{
    // CPU preprocessing: Lanczos resize to 512x512, (x/255 - 0.5)/0.5, CHW float32
    const vlm::PixelInput px = vlm::preprocess(image, vlm_amba::kImageSize, m_cfg.image_mean, m_cfg.image_std);

    const afi::Flexidag_io_memblk_t &inPix = m_visionObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kVisIn_Pixels);
    const afi::Flexidag_io_memblk_t &inMask = m_visionObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kVisIn_PixelMask);
    // copy the pixels into the flexidag input buffer; pixel_attention_mask is all ones (no padding)
    std::memcpy(inPix.pBuffer, px.chw.data(), px.chw.size() * sizeof(float));
    std::memset(inMask.pBuffer, 1, static_cast<size_t>(vlm_amba::kImageSize) * vlm_amba::kImageSize);

    // blocking run, then copy the features out (the output buffer is only valid until the next run)
    const uint32_t Rval = m_visionObj.AmbaFlexiRun(afi::flexidag_trigger_type_t::FD_TGR_MODE_BLOCK);
    if (Rval == 0U)
    {
        const afi::Flexidag_io_memblk_t &out = m_visionObj.AmbaFlexiGetNnOutputBufInfo(0U, vlm_amba::kVisOut_Features);
        std::memcpy(m_features.data(), out.pBuffer, m_features.size() * sizeof(float));
    }
    return Rval;
}

// Token id -> embedding vector [kHidden] via the embed flexibin (one token per run).
uint32_t VLMAmbaFwk::EmbedToken(int64_t id, float *dst)
{
    const afi::Flexidag_io_memblk_t &in = m_embedObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kEmbIn_Ids);
    *static_cast<vlm_amba::TokenIdT *>(in.pBuffer) = static_cast<vlm_amba::TokenIdT>(id);

    const uint32_t Rval = m_embedObj.AmbaFlexiRun(afi::flexidag_trigger_type_t::FD_TGR_MODE_BLOCK);
    if (Rval == 0U)
    {
        const afi::Flexidag_io_memblk_t &out = m_embedObj.AmbaFlexiGetNnOutputBufInfo(0U, vlm_amba::kEmbOut_Embeds);
        std::memcpy(dst, out.pBuffer, static_cast<size_t>(vlm_amba::kHidden) * sizeof(float));
    }
    return Rval;
}

// B3: start of a new sequence - the past_key_values inputs of the decoder flexibin become all zeros
// (they are also fully masked out by attention_mask until real tokens are written).
void VLMAmbaFwk::ResetKv()
{
    const size_t bytes = static_cast<size_t>(vlm_amba::kKvHeads) * vlm_amba::kMaxPast * vlm_amba::kHeadDim * sizeof(float);
    for (uint32_t i = 0U; i < 2U * vlm_amba::kLayers; ++i)
    {
        const afi::Flexidag_io_memblk_t &past = m_decoderObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kDecIn_PastBase + i);
        std::memset(past.pBuffer, 0, bytes);
    }
}

// Slides the KV window by one token: past <- present, newest token last (oldest slot dropped).
void VLMAmbaFwk::UpdateKv()
{
    constexpr size_t kRow = vlm_amba::kHeadDim;
    constexpr size_t kPastHead = static_cast<size_t>(vlm_amba::kMaxPast) * kRow;
    constexpr size_t kPresHead = (vlm_amba::kPresentIsFullCache ? static_cast<size_t>(vlm_amba::kMaxPast) + 1U : 1U) * kRow;

    for (uint32_t i = 0U; i < 2U * vlm_amba::kLayers; ++i)
    {
        float *past = static_cast<float *>(m_decoderObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kDecIn_PastBase + i).pBuffer);
        const float *pres = static_cast<const float *>(m_decoderObj.AmbaFlexiGetNnOutputBufInfo(0U, vlm_amba::kDecOut_PresentBase + i).pBuffer);
        for (int h = 0; h < vlm_amba::kKvHeads; ++h)
        {
            float *pastH = past + h * kPastHead;
            const float *presH = pres + h * kPresHead;
            if (vlm_amba::kPresentIsFullCache)
            {
                std::memcpy(pastH, presH + kRow, kPastHead * sizeof(float));
            }
            else
            {
                std::memmove(pastH, pastH + kRow, (kPastHead - kRow) * sizeof(float));
                std::memcpy(pastH + (kPastHead - kRow), presH, kRow * sizeof(float));
            }
        }
    }
}

// One decoder run for ONE token. `position` is its absolute position, `pastLen` the number of tokens
// already in the KV window. On success *logits points into the decoder output buffer (valid until the next run).
uint32_t VLMAmbaFwk::DecoderStep(const float *embed, int64_t position, int64_t pastLen, const float **logits)
{
    const afi::Flexidag_io_memblk_t &inEmb = m_decoderObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kDecIn_Embeds);
    const afi::Flexidag_io_memblk_t &inMask = m_decoderObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kDecIn_Mask);
    const afi::Flexidag_io_memblk_t &inPos = m_decoderObj.AmbaFlexiGetNnInputBufInfo(0U, vlm_amba::kDecIn_Pos);

    std::memcpy(inEmb.pBuffer, embed, static_cast<size_t>(vlm_amba::kHidden) * sizeof(float));

    // left-padded window: the last pastLen past slots and the current token are visible
    vlm_amba::MaskT *mask = static_cast<vlm_amba::MaskT *>(inMask.pBuffer);
    const int64_t firstValid = vlm_amba::kMaxPast - std::min<int64_t>(pastLen, vlm_amba::kMaxPast);
    for (int64_t i = 0; i <= vlm_amba::kMaxPast; ++i)
    {
        mask[i] = static_cast<vlm_amba::MaskT>(i >= firstValid ? 1 : 0);
    }
    *static_cast<vlm_amba::PosT *>(inPos.pBuffer) = static_cast<vlm_amba::PosT>(position);

    // past_key_values.* inputs already hold the KV window written by the previous UpdateKv()
    const uint32_t Rval = m_decoderObj.AmbaFlexiRun(afi::flexidag_trigger_type_t::FD_TGR_MODE_BLOCK);
    if (Rval == 0U)
    {
        *logits = static_cast<const float *>(m_decoderObj.AmbaFlexiGetNnOutputBufInfo(0U, vlm_amba::kDecOut_Logits).pBuffer);
        UpdateKv();  // feed present.* back as the next step's past_key_values.*
    }
    return Rval;
}

// Step B: image + question -> answer text (see the workflow at the top of this file).
uint32_t VLMAmbaFwk::VLM_Amba_Main(const vlm::ImageU8 &image, const std::string &question, int maxNewTokens)
{
    m_text.clear();
    m_outIds.clear();
    if (!m_tokReady) { return 1U; }  // VLM_AmbaInit() was not run or failed

    // 1) image -> image features (vision flexibin)
    uint32_t Rval = RunVision(image);
    if (Rval != 0U) { return Rval; }

    // 2) prompt ids; the window must hold the prompt plus the generated tokens
    const std::vector<int64_t> ids = vlm::vlm_prompt_ids(m_tok, m_cfg, question);
    if (static_cast<int64_t>(ids.size()) >= vlm_amba::kMaxPast) { return 2U; }
    maxNewTokens = std::min<int>(maxNewTokens, vlm_amba::kMaxPast - static_cast<int>(ids.size()) + 1);

    // 3) prefill: one token per run, <image> positions take the vision features instead of an embedding lookup.
    //    Token i has position i and i tokens already in the KV window. Logits of the last token are kept.
    ResetKv();
    std::vector<float> embed(vlm_amba::kHidden);
    const float *logits = nullptr;
    int64_t imgIdx = 0;
    for (size_t i = 0U; (i < ids.size()) && (Rval == 0U); ++i)
    {
        if (ids[i] == m_imageTokenId)
        {
            if (imgIdx >= vlm_amba::kImageTokens) { return 3U; }
            std::memcpy(embed.data(), &m_features[static_cast<size_t>(imgIdx) * vlm_amba::kHidden], embed.size() * sizeof(float));
            ++imgIdx;
        }
        else
        {
            Rval = EmbedToken(ids[i], embed.data());
        }
        if (Rval == 0U) { Rval = DecoderStep(embed.data(), static_cast<int64_t>(i), static_cast<int64_t>(i), &logits); }
    }
    if ((Rval != 0U) || (logits == nullptr)) { return (Rval != 0U) ? Rval : 4U; }

    // 4) greedy decode: the first token comes from the prefill logits, each later one from
    //    embed(previous token) -> decoder step -> argmax. The last generated token is never fed back.
    int64_t pastLen = static_cast<int64_t>(ids.size());
    int64_t next = std::max_element(logits, logits + vlm_amba::kVocab) - logits;
    m_outIds.push_back(next);
    while ((static_cast<int>(m_outIds.size()) < maxNewTokens) && (next != m_stopTokenId))
    {
        Rval = EmbedToken(next, embed.data());
        if (Rval == 0U) { Rval = DecoderStep(embed.data(), pastLen, pastLen, &logits); }
        if (Rval != 0U) { break; }
        ++pastLen;
        next = std::max_element(logits, logits + vlm_amba::kVocab) - logits;
        m_outIds.push_back(next);
    }

    // 5) token ids -> text (CPU), special tokens skipped
    m_text = m_tok.decode(m_outIds, true);
    return Rval;
}
