"""Builds vendor/rife/rife_v4.26_flow.onnx, the network Motio runs for frame interpolation.

Motio does not let RIFE warp the pictures itself. It only needs the motion: the network's final
sampling grid (one per source picture) and the blend mask between them, computed on a small copy
of the frames. The warp is then done on the GPU at full size (src/warp.wgsl). This script cuts the
RIFE v4.26 ONNX graph at those two tensors and renames them `grid` and `mask`.

Input: rife_v4.26.onnx from the `external-models` release of AmusementClub/vs-mlrt
(https://github.com/AmusementClub/vs-mlrt/releases/tag/external-models, rife_v4.26.7z, the
`rife_v2` variant). RIFE itself is by hzwer (https://github.com/hzwer/Practical-RIFE).

Usage: python tools/rife_flow_export.py <path to rife_v2/rife_v4.26.onnx> [output path]
Needs: pip install onnx
"""
import sys
from pathlib import Path

import onnx
from onnx import utils

GRID = "/Transpose_5_output_0"  # sampling grid, shape [2, H, W, 2], values -1..1
MASK = "/Sigmoid_output_0"      # blend weight of the first picture, shape [1, 1, H, W]


def main() -> None:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "vendor" / "rife" / "rife_v4.26_flow.onnx"
    model = onnx.load(str(src))
    model = onnx.shape_inference.infer_shapes(model)
    model = utils.Extractor(model).extract_model(["input"], [GRID, MASK])
    # Name the two results with Identity nodes and give them readable shapes.
    del model.graph.output[:]
    for src_name, name, dims in ((GRID, "grid", ["two", "height", "width", 2]), (MASK, "mask", ["batch", 1, "height", "width"])):
        model.graph.node.append(onnx.helper.make_node("Identity", [src_name], [name]))
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, dims))
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    print(f"{dst}: {len(model.graph.node)} nodes, outputs {[o.name for o in model.graph.output]}")


if __name__ == "__main__":
    main()
