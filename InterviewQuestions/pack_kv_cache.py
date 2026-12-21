#!/usr/bin/env python3
"""Pack per-layer KV-cache inputs/outputs into a few 4D tensors.
 
  past_key_values.{i}.key   [B,kvh,P,H] x L  ->  past_keys      [B, L*kvh, P, H]
  past_key_values.{i}.value [B,kvh,P,H] x L  ->  past_values    [B, L*kvh, P, H]
  present.{i}.key           [B,kvh,T,H] x L  ->  present_keys   [B, L*kvh, T, H]
  present.{i}.value         [B,kvh,T,H] x L  ->  present_values [B, L*kvh, T, H]
 
Layer i occupies channels [i*kvh, (i+1)*kvh). Raw .bin files of the packed
tensors are simply the per-layer files concatenated in layer order.
 
Usage:
    python3 pack_kv_cache.py decoder_model_merged_static4d_std.onnx [-o out.onnx] [--verify]
"""
import argparse
import os
import re
 
import numpy as np
import onnx
from onnx import helper, numpy_helper
 
PAST_RE = re.compile(r"^past_key_values\.(\d+)\.(key|value)$")
PRESENT_RE = re.compile(r"^present\.(\d+)\.(key|value)$")
PACKED_IN = {"key": "past_keys", "value": "past_values"}
PACKED_OUT = {"key": "present_keys", "value": "present_values"}
 
 
def dims(vi):
    return [d.dim_value for d in vi.type.tensor_type.shape.dim]
 
 
def collect(values, regex):
    found = {"key": {}, "value": {}}
    for v in values:
        m = regex.match(v.name)
        if m:
            found[m.group(2)][int(m.group(1))] = v
    return found
 
 
def pack(model):
    g = model.graph
    past = collect(g.input, PAST_RE)
    present = collect(g.output, PRESENT_RE)
    layers = sorted(past["key"])
    if not layers or layers != list(range(len(layers))):
        raise RuntimeError("expected past_key_values.0..N-1 inputs")
    kvh = dims(past["key"][0])[1]
    head_nodes, tail_nodes = [], []
 
    new_inputs = [i for i in g.input if not PAST_RE.match(i.name)]
    for kind in ("key", "value"):
        b, _, p, h = dims(past[kind][0])
        name = PACKED_IN[kind]
        new_inputs.append(helper.make_tensor_value_info(
            name, past[kind][0].type.tensor_type.elem_type, [b, kvh * len(layers), p, h]))
        for i in layers:
            starts, ends, axes = f"{name}__s{i}", f"{name}__e{i}", f"{name}__axes"
            g.initializer.append(numpy_helper.from_array(np.array([i * kvh], np.int64), starts))
            g.initializer.append(numpy_helper.from_array(np.array([(i + 1) * kvh], np.int64), ends))
            if i == 0:
                g.initializer.append(numpy_helper.from_array(np.array([1], np.int64), axes))
            # Keep the old tensor name so every consumer stays wired unchanged.
            head_nodes.append(helper.make_node("Slice", [name, starts, ends, axes], [past[kind][i].name],
                                               name=f"{name}/slice_{i}"))
 
    new_outputs = [o for o in g.output if not PRESENT_RE.match(o.name)]
    for kind in ("key", "value"):
        b, _, t, h = dims(present[kind][0])
        name = PACKED_OUT[kind]
        new_outputs.append(helper.make_tensor_value_info(
            name, present[kind][0].type.tensor_type.elem_type, [b, kvh * len(layers), t, h]))
        tail_nodes.append(helper.make_node("Concat", [present[kind][i].name for i in layers], [name],
                                           axis=1, name=f"{name}/concat"))
 
    nodes = head_nodes + list(g.node) + tail_nodes
    g.ClearField("node")
    g.node.extend(nodes)
    g.ClearField("input")
    g.input.extend(new_inputs)
    g.ClearField("output")
    g.output.extend(new_outputs)
    g.ClearField("value_info")
    return model
 
 
def verify(src, dst):
    import onnxruntime as ort
 
    a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    past_len = next(i.shape[2] for i in a.get_inputs() if PAST_RE.match(i.name))
    feeds = {}
    for i in a.get_inputs():
        if "position" in i.name:
            feeds[i.name] = np.broadcast_to(np.arange(past_len, past_len + i.shape[-1], dtype=np.int64), i.shape).copy()
        elif "int64" in i.type:
            feeds[i.name] = np.ones(i.shape, dtype=np.int64)
        else:
            feeds[i.name] = rng.standard_normal(i.shape).astype(np.float32)
    n_layers = sum(1 for k in feeds if PAST_RE.match(k)) // 2
    packed = {k: v for k, v in feeds.items() if not PAST_RE.match(k)}
    for kind in ("key", "value"):
        packed[PACKED_IN[kind]] = np.concatenate([feeds[f"past_key_values.{i}.{kind}"] for i in range(n_layers)], 1)
    ra = dict(zip([o.name for o in a.get_outputs()], a.run(None, feeds)))
    rb = dict(zip([o.name for o in b.get_outputs()], b.run(None, packed)))
    diff = float(np.max(np.abs(ra["logits"] - rb["logits"])))
    for kind in ("key", "value"):
        ref = np.concatenate([ra[f"present.{i}.{kind}"] for i in range(n_layers)], 1)
        diff = max(diff, float(np.max(np.abs(ref - rb[PACKED_OUT[kind]]))))
    print(f"verify: inputs {len(a.get_inputs())} -> {len(b.get_inputs())}, "
          f"outputs {len(a.get_outputs())} -> {len(b.get_outputs())}, max|diff|={diff:.3e}")
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("-o", "--output", help="default: <model>_packedkv.onnx")
    ap.add_argument("--verify", action="store_true", help="compare outputs with onnxruntime")
    args = ap.parse_args()
 
    out = args.output or os.path.splitext(args.model)[0] + "_packedkv.onnx"
    model = pack(onnx.load(args.model))
    onnx.checker.check_model(model)
    onnx.save(model, out)
    for kind, vs in (("input", model.graph.input), ("output", model.graph.output)):
        for v in vs:
            print(kind, v.name, dims(v))
    print(f"saved {out}")
    if args.verify:
        verify(args.model, out)
 
 
if __name__ == "__main__":
    main()