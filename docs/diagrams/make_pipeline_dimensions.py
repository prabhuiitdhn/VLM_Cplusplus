"""Draws docs/diagrams/6_pipeline_with_dimensions.png: SmolVLM-256M end-to-end ONNX pipeline with every tensor shape.

Run from the repo root:  python docs/diagrams/make_pipeline_dimensions.py
Needs matplotlib only. The shapes are the ones of the models in models/SmolVLM-256M-Instruct (default prompt = 82 tokens).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "6_pipeline_with_dimensions.png")
W, H = 108, 178
MONO = "DejaVu Sans Mono"

C = {  # (header colour, body colour)
    "io": ("#455A64", "#ECEFF1"),
    "pre": ("#6D4C41", "#EFEBE9"),
    "vis": ("#1565C0", "#E3F2FD"),
    "emb": ("#2E7D32", "#E8F5E9"),
    "mrg": ("#6A1B9A", "#F3E5F5"),
    "dec": ("#E65100", "#FFF3E0"),
    "op": ("#37474F", "#FAFAFA"),
    "out": ("#B71C1C", "#FFEBEE"),
}

fig, ax = plt.subplots(figsize=(16 * W / 104, H * 0.157))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, top, w, title, lines, kind, lh=2.25, fs=10.5, title_fs=12.5):
    head, body = C[kind]
    h = 4.2 + lh * len(lines) + 1.0
    y = top - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=body, ec=head, lw=2.2, zorder=2))
    ax.add_patch(FancyBboxPatch((x, top - 4.2), w, 4.2, boxstyle="round,pad=0,rounding_size=1.2", fc=head, ec=head, lw=2.2, zorder=3))
    ax.text(x + 1.4, top - 2.1, title, color="white", fontsize=title_fs, fontweight="bold", va="center", ha="left", zorder=4)
    for i, ln in enumerate(lines):
        ax.text(x + 1.6, top - 4.2 - 0.9 - lh * (i + 0.5), ln, fontsize=fs, family=MONO, va="center", ha="left", color="#212121", zorder=4)
    return y  # bottom


def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None, color="#263238", fs=10.5, ha="left"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, lw=2.4, color=color, zorder=1))
    if label:
        ax.text(lx if lx is not None else x1 + 1.2, ly if ly is not None else (y1 + y2) / 2, label, fontsize=fs, family=MONO,
                color="#BF360C", va="center", ha=ha, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))


LX, RX, BW = 3, 55, 42  # left / right column x and box width
CX = 50

ax.text(CX, H - 2.5, "SmolVLM-256M-Instruct  -  end-to-end ONNX Runtime pipeline with tensor shapes", fontsize=19, fontweight="bold",
        ha="center", va="center", color="#212121")
ax.text(CX, H - 6.0, "3 ONNX models:  vision_encoder.onnx  +  embed_tokens.onnx  +  decoder_model_merged.onnx   |   default prompt = 82 tokens",
        fontsize=12, ha="center", va="center", color="#546E7A")

# ---- inputs ---------------------------------------------------------------------------------------------------------------
top = H - 10
b = box(LX, top, BW, "INPUT  picture (jpg / png, any size)", ["e.g. image_1.jpg  768 x 384"], "io")
box(RX, top, BW, "INPUT  question text", ['"Describe this image in one sentence."'], "io")
y_in = b
arrow(LX + BW / 2, y_in, LX + BW / 2, y_in - 4)
arrow(RX + BW / 2, y_in, RX + BW / 2, y_in - 4)

# ---- A / D ----------------------------------------------------------------------------------------------------------------
top = y_in - 4
b = box(LX, top, BW, "[A]  load_image + preprocess", ["Lanczos resize to 512 x 512", "x / 255,  (x - 0.5) / 0.5", "RGB, planar CHW  (value range -1 .. 1)"], "pre")
box(RX, top, BW, "[D]  build prompt + tokenizer.json", ["template + 64 x <image> + question", "byte-level BPE  ->  ids", "(64 of the 82 ids are 49190 = <image>)"], "pre")
y_ad = b
arrow(LX + 6, y_ad, LX + 6, y_ad - 8.5, "pixel_values         float32 [1,1,3,512,512]\npixel_attention_mask BOOL    [1,1,512,512]", LX + 8, y_ad - 4.2)
arrow(RX + 6, y_ad, RX + 6, y_ad - 8.5, "input_ids  int64 [1,82]", RX + 8, y_ad - 4.2)

# ---- models 1 and 2 -------------------------------------------------------------------------------------------------------
top = y_ad - 8.5
b = box(LX, top, BW, "MODEL 1   vision_encoder.onnx",
        ["in : pixel_values          float32 [1,1,3,512,512]", "     pixel_attention_mask  BOOL    [1,1,512,512]", "out: image_features         float32 [1,64,576]",
         "(12 SigLIP layers, 93.5 M params)"], "vis")
box(RX, top, BW, "MODEL 2   embed_tokens.onnx",
    ["in : input_ids       int64   [1,82]", "out: inputs_embeds    float32 [1,82,576]", "(one Gather on a 49280 x 576 table)", ""], "emb")
y_m12 = b

# ---- merge ----------------------------------------------------------------------------------------------------------------
top = y_m12 - 5
arrow(LX + BW / 2, y_m12, 30, top, "image_features [64,576]", LX + BW / 2 + 1, y_m12 - 2.5)
arrow(RX + BW / 2, y_m12, 70, top, "inputs_embeds [1,82,576]", RX + BW / 2 - 1, y_m12 - 2.5, ha="right")
b = box(15, top, 70, "[F]   MERGE", ["rows 5..68 of inputs_embeds [1,82,576] are overwritten", "with the 64 rows of image_features [64,576]", "(the 64 <image> placeholder positions)"], "mrg")
y_mg = b
arrow(CX, y_mg, CX, y_mg - 6, "inputs_embeds  float32 [1,82,576]", CX + 1.5, y_mg - 3)

# ---- prefill --------------------------------------------------------------------------------------------------------------
top = y_mg - 6
b = box(4, top, 92, "MODEL 3   decoder_model_merged.onnx   -   PREFILL (once)   T = 82,  past = 0",
        ["in : inputs_embeds   float32 [1,82,576]",
         "     attention_mask   int64   [1,82]               (past + T, all ones)",
         "     position_ids     int64   [1,82]               (0 .. 81)",
         "     past_key_values.0..29 .key/.value   float32 [1,3,0,64]   (60 tensors, empty)",
         "out: logits           float32 [1,82,49280]         (only the last row is used)",
         "     present.0..29 .key/.value           float32 [1,3,82,64]  (60 tensors)",
         "(30 layers, 9 q-heads / 3 KV-heads, head_dim 64)"], "dec")
y_pf = b
arrow(CX, y_pf, CX, y_pf - 4)
# ---- argmax / embed -------------------------------------------------------------------------------------------------------
top = y_pf - 4
b = box(15, top, 70, "argmax", ["argmax(logits[0, 81, :])  ->  first token id   (int64, 1 value)"], "op")
arrow(CX, b, CX, b - 4)
top = b - 4
emb_top = top
b = box(15, top, 70, "MODEL 2   embed_tokens.onnx   (that new token)", ["in : input_ids  int64 [1,1]       out: inputs_embeds  float32 [1,1,576]"], "emb")
emb_mid = (emb_top + b) / 2
arrow(CX, b, CX, b - 4)

# ---- decode loop ----------------------------------------------------------------------------------------------------------
top = b - 4
b = box(4, top, 92, "MODEL 3   decoder_model_merged.onnx   -   DECODE (repeat for every token)   T = 1",
        ["in : inputs_embeds   float32 [1,1,576]",
         "     attention_mask   int64   [1,past+1]          (83, 84, ...)",
         "     position_ids     int64   [1,1]               (82, 83, ...)",
         "     past_key_values.*  float32 [1,3,past,64]     <- previous present.*",
         "out: logits           float32 [1,1,49280]",
         "     present.*        float32 [1,3,past+1,64]     -> becomes the next past"], "dec")
y_dc = b
arrow(CX, y_dc, CX, y_dc - 4)

# ---- stop + text ----------------------------------------------------------------------------------------------------------
top = y_dc - 4
stop_top = top
b = box(15, top, 70, "argmax / stop", ["argmax -> next token id;  stop at <end_of_utterance> (49279) or max-new"], "op")
stop_mid = b + 2.4
# loop-back: next token goes to embed_tokens again, then decode again
LOOP_X = 99
ax.plot([85, LOOP_X, LOOP_X], [stop_mid, stop_mid, emb_mid], color="#E65100", lw=2.6, zorder=1, solid_capstyle="round")
ax.add_patch(FancyArrowPatch((LOOP_X, emb_mid), (85.3, emb_mid), arrowstyle="-|>", mutation_scale=22, lw=2.6, color="#E65100", zorder=1))
ax.text(LOOP_X + 2.2, (stop_mid + emb_mid) / 2, "LOOP:  next token id -> embed_tokens -> decode again\n(KV-cache grows by 1 position per step)",
        fontsize=10, rotation=90, va="center", ha="center", color="#BF360C", fontweight="bold")
arrow(CX, b, CX, b - 4, "stop", CX + 1.5, b - 2)
top = b - 4
b = box(15, top, 70, "OUTPUT", ["token ids  int64 [n]   ->   tokenizer.decode   ->   TEXT"], "out", fs=11.5)

# ---- caption --------------------------------------------------------------------------------------------------------------
cap = ("Figure.  Data flow of the pure-C++ ONNX Runtime pipeline (src/engine/vlm_pipeline.cpp).  The picture is resized to 512 x 512 and normalised "
       "([A]); the vision encoder turns it\ninto 64 image tokens of width 576 (MODEL 1).  The question is wrapped in the chat template with 64 <image> placeholders and "
       "tokenised to 82 ids ([D]);\nembed_tokens looks the ids up (MODEL 2) and the 64 placeholder rows are replaced by the image features ([F]).  The merged "
       "sequence is run once through the decoder\n(prefill, T = 82) which fills the KV-cache, then one token at a time (T = 1) until <end_of_utterance>.  "
       "Colours:  blue = vision encoder, green = embedding lookup,\npurple = merge, orange = decoder, brown = CPU pre-processing, grey = glue, red = result.  "
       "N = 1 image; KV tensors are [batch, 3 KV-heads, past, 64].")
ax.text(CX, b - 5, cap, fontsize=10.5, ha="center", va="top", color="#37474F", linespacing=1.5)

fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
print("saved", OUT)
