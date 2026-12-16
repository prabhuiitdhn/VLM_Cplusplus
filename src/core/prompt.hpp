// Builds the SmolVLM chat prompt exactly like the HF processor does for a single, non-split image.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"
#include "tokenizer.hpp"

namespace vlm {

// "<|im_start|>User:<fake_token_around_image><global-img><image>*N<fake_token_around_image>{text}<end_of_utterance>\nAssistant:"
std::string vlm_prompt_text(const VlmConfig& cfg, const std::string& user_text);
std::vector<int64_t> vlm_prompt_ids(const Tokenizer& tok, const VlmConfig& cfg, const std::string& user_text);

// Text-only chat prompt for plain LLMs (SmolLM2 style ChatML) used by the text-decoder experiments.
std::string chat_prompt_text(const std::string& user_text);

}  // namespace vlm
