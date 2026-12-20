# input_bin_images_amba - raw `.bin` inputs for converting the ONNX models (e.g. to flexibin)

One sub-folder per ONNX model. **Every input tensor is a folder named after the ONNX input (no extension), and the data is `0.bin` inside it**
(sample index 0; a second sample would be `1.bin`). Files are **raw little-endian with no header**; dtype / shape / byte size are listed in the
`manifest.txt` next to them.

```
input_bin_images_amba/
├── generate_all.ps1                     regenerates everything below
├── vision_encoder_bin/                  onnx/vision_encoder.onnx      -> output image_features float32 [1,64,576]
│   ├── manifest.txt
│   └── <picture>/
│       ├── pixel_values/0.bin           float32 [1,1,3,512,512]  3,145,728 B  (RGB, CHW, Lanczos, (x/255-0.5)/0.5)
│       └── pixel_attention_mask/0.bin   BOOL    [1,1,512,512]      262,144 B  (all 1)
├── embedding_token_bin/                 onnx/embed_tokens.onnx        -> output inputs_embeds float32 [1,T,576]
│   ├── manifest.txt                     (prompt text + all ids)
│   ├── prefill/                         T = 82
│   │   ├── int64/input_ids/0.bin        int64  [1,82]   656 B   (the model's declared dtype)
│   │   ├── int32/input_ids/0.bin        int32  [1,82]   328 B
│   │   └── uint16/input_ids/0.bin       uint16 [1,82]   164 B   (max id 49279 < 65536)
│   └── decode_step/                     T = 1 (one generated token)
│       └── {int64,int32,uint16}/input_ids/0.bin   [1,1]   8 / 4 / 2 B
└── decoder_model_bin/                   onnx/decoder_model_merged.onnx -> outputs logits, present.*
    └── <picture>/
        ├── manifest.txt
        ├── prefill/                     T = 82, past = 0
        │   ├── inputs_embeds/0.bin              float32 [1,82,576]   (image features merged in)
        │   ├── int64/attention_mask/0.bin       int64   [1,82]       the model's declared dtype
        │   ├── int64/position_ids/0.bin         int64   [1,82]       (0..81)
        │   ├── int8/attention_mask/0.bin        int8    [1,82]       same 0/1 values, 1 byte each (dtype change only, not quantization)
        │   ├── int8/position_ids/0.bin          int8    [1,82]       same values; only valid while positions <= 127
        │   └── past_key_values.<L>.key/0.bin and past_key_values.<L>.value/0.bin   float32 [1,3,0,64]  EMPTY (0 bytes), L = 0..29  (60 folders)
        └── decode_step/                 T = 1, past = 82 (first generated token fed)
            ├── inputs_embeds/0.bin              float32 [1,1,576]
            ├── int64/attention_mask/0.bin       int64   [1,83]
            ├── int64/position_ids/0.bin         int64   [1,1]        (= 82)
            ├── int8/attention_mask/0.bin        int8    [1,83]
            ├── int8/position_ids/0.bin          int8    [1,1]
            └── past_key_values.<L>.key/0.bin and past_key_values.<L>.value/0.bin   float32 [1,3,82,64]  62,976 B each, real values from the prefill
```

Integer inputs are stored once per dtype in their own sub-folder (`int64/`, `int8/`, `int32/`, `uint16/`) under the **same input-folder name**, so a
converter can be pointed at one dtype folder and keep the ONNX input names. Float32 tensors (`inputs_embeds`, `past_key_values.*`) have no dtype folder.

## How to regenerate

```powershell
.\build.bat                                                     # once: builds the tools into build\bin
powershell -ExecutionPolicy Bypass -File input_bin_images_amba\generate_all.ps1 -Clean
powershell -ExecutionPolicy Bypass -File input_bin_images_amba\generate_all.ps1 -Prompt "What is in this image?"
```

| Folder | Tool (source in `src/apps/`) |
|---|---|
| `vision_encoder_bin` | `vision_encoder_inputs_to_bin.cpp` -> `build\bin\vision_encoder_inputs_to_bin.exe` |
| `embedding_token_bin` | `embed_tokens_inputs_to_bin.cpp` -> `build\bin\embed_tokens_inputs_to_bin.exe` |
| `decoder_model_bin` | `decoder_model_merged_inputs_to_bin.cpp` -> `build\bin\decoder_model_merged_inputs_to_bin.exe` |

The pictures come from `input_images/`; the prompt defaults to `Describe this image in one sentence.`.

## Notes

- The prompt length depends on the question text (`Describe this image.` = 79 tokens, the default = 82). The 64 `<image>` tokens are fixed.
- A static-shape compiler cannot use the empty `past_key_values` of the prefill set: compile the prefill graph without KV inputs, or with a fixed past length.
- All files are from the fp32 model; `--variant` on the tools only changes which ONNX graph is run.
- Pixel preprocessing is a Lanczos resize like PIL's but not bit-identical to PIL/OpenCV (mean abs difference about 0.035 on the -1..1 scale).
