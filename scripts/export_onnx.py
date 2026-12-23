#!/usr/bin/env python3
"""Helpers to export PyTorch models to ONNX (opset 17) and apply dynamic INT8 quantization."""
import argparse
import os


def export_and_quantize(pt_model, example_input, out_fp32: str, out_int8: str = None,
                        input_names=("input",), output_names=("logits",), opset: int = 17,
                        dynamic_batch: bool = True):
    import torch

    pt_model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(out_fp32)), exist_ok=True)
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {n: {0: "batch"} for n in input_names}
        dynamic_axes.update({n: {0: "batch"} for n in output_names})

    try:
        torch.onnx.export(
            pt_model,
            example_input,
            out_fp32,
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            pt_model,
            example_input,
            out_fp32,
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )
    print(f"Exported FP32 ONNX: {out_fp32} ({os.path.getsize(out_fp32) / 1e6:.2f} MB)")

    if out_int8:
        quantize_int8(out_fp32, out_int8)


def quantize_int8(src_onnx: str, dst_onnx: str):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(os.path.dirname(os.path.abspath(dst_onnx)), exist_ok=True)
    quantize_dynamic(src_onnx, dst_onnx, weight_type=QuantType.QUInt8)
    print(f"Quantized INT8 ONNX: {dst_onnx} ({os.path.getsize(dst_onnx) / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Quantize an existing FP32 ONNX model to dynamic INT8.")
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    quantize_int8(args.src, args.dst)


if __name__ == "__main__":
    main()
