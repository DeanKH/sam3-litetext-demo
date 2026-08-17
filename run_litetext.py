#!/usr/bin/env python3
"""SAM3-LiteText inference: image + text prompt -> segmentation mask."""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CHECKPOINT_DIR = os.path.join(
    _SCRIPT_DIR, "..", "efficientsam3", "sam3_checkpoints"
)

PRESET_MODELS = {
    "mobileclip-s0": {
        "checkpoint": "efficient_sam3_image_encoder_mobileclip_s0_ctx16.pt",
        "backbone_type": "MobileCLIP-S0",
        "context_length": 16,
    },
    "mobileclip-s1": {
        "checkpoint": "efficient_sam3_image_encoder_mobileclip_s1_ctx16.pt",
        "backbone_type": "MobileCLIP-S1",
        "context_length": 16,
    },
    "mobileclip2-l": {
        "checkpoint": "efficient_sam3_image_encoder_mobileclip2_l_ctx16.pt",
        "backbone_type": "MobileCLIP2-L",
        "context_length": 16,
    },
}

_BACKBONE_FROM_FILENAME = [
    (re.compile(r"mobileclip2[_\-]l", re.IGNORECASE), "MobileCLIP2-L"),
    (re.compile(r"mobileclip[_\-]s0", re.IGNORECASE), "MobileCLIP-S0"),
    (re.compile(r"mobileclip[_\-]s1", re.IGNORECASE), "MobileCLIP-S1"),
]

_CTX_FROM_FILENAME = re.compile(r"ctx(\d+)", re.IGNORECASE)


def resolve_model_args(args):
    backbone_type = args.backbone_type
    context_length = args.context_length
    checkpoint_path = args.checkpoint

    if args.model:
        preset = PRESET_MODELS[args.model]
        checkpoint_path = os.path.join(_CHECKPOINT_DIR, preset["checkpoint"])
        if backbone_type is None:
            backbone_type = preset["backbone_type"]
        if context_length is None:
            context_length = preset["context_length"]

    if backbone_type is None:
        fname = os.path.basename(checkpoint_path)
        for pattern, bt in _BACKBONE_FROM_FILENAME:
            if pattern.search(fname):
                backbone_type = bt
                break
        if backbone_type is None:
            backbone_type = "MobileCLIP2-L"

    if context_length is None:
        fname = os.path.basename(checkpoint_path)
        m = _CTX_FROM_FILENAME.search(fname)
        context_length = int(m.group(1)) if m else 16

    return checkpoint_path, backbone_type, context_length


def parse_args():
    p = argparse.ArgumentParser(description="SAM3-LiteText inference")
    p.add_argument(
        "--model",
        default=None,
        choices=sorted(PRESET_MODELS.keys()),
        help="Preset model name (auto-resolves checkpoint, backbone-type, context-length)",
    )
    p.add_argument("--checkpoint", default=None, help="Path to checkpoint (.pt)")
    p.add_argument("--image", required=True, help="Path to input image")
    p.add_argument("--prompt", required=True, help="Text prompt (e.g. 'dog')")
    p.add_argument("--output", default="result.png", help="Output segmentation image path")
    p.add_argument(
        "--backbone-type",
        default=None,
        choices=["MobileCLIP-S0", "MobileCLIP-S1", "MobileCLIP2-L"],
        help="Text encoder backbone type (auto-detected from checkpoint name if omitted)",
    )
    p.add_argument("--context-length", type=int, default=None, help="Tokenization context length (auto-detected if omitted)")
    p.add_argument("--pos-embed-table-size", type=int, default=77, help="Positional embedding table size in checkpoint")
    p.add_argument("--interpolate-pos-embed", action="store_true", default=False, help="Interpolate (legacy) vs slice (default)")
    p.add_argument("--confidence-threshold", type=float, default=0.4)
    p.add_argument(
        "--load-dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16", "int8"],
        help="Model weight dtype on load: fp32 (default), bf16/fp16 cast, or int8 weight-only quantization (torchao). Inference still runs under bf16 autocast.",
    )
    p.add_argument(
        "--seg",
        default=None,
        metavar="DIR",
        help="If set, save individual segment masks to this directory as <ID>_<PROB>.png",
    )
    return p.parse_args()


def save_individual_masks(state, image_pil, seg_dir):
    os.makedirs(seg_dir, exist_ok=True)
    masks = state.get("masks")
    scores = state.get("scores")
    if masks is None or len(masks) == 0:
        print("No masks to save.")
        return
    w, h = image_pil.size
    for i in range(masks.shape[0]):
        prob = scores[i].item()
        mask_np = masks[i, 0].cpu().numpy().astype(np.uint8) * 255
        mask_img = Image.fromarray(mask_np, mode="L")
        mask_img = mask_img.resize((w, h), resample=Image.NEAREST)
        fname = f"{i}_{prob:.4f}.png"
        mask_img.save(os.path.join(seg_dir, fname))
        print(f"  saved mask: {fname}")


def main():
    args = parse_args()

    if args.model is None and args.checkpoint is None:
        p = argparse.ArgumentParser(description="SAM3-LiteText inference")
        p.error("one of --model or --checkpoint is required")

    checkpoint_path, backbone_type, context_length = resolve_model_args(args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Backbone: {backbone_type}, context_length: {context_length}")

    import sam3.model_builder as _mb
    bpe_path = os.path.join(
        os.path.dirname(os.path.abspath(_mb.__file__)),
        "..", "assets", "bpe_simple_vocab_16e6.txt.gz",
    )
    print(f"BPE path: {bpe_path}")
    print(f"Loading model ({backbone_type}, ctx={context_length})...")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=checkpoint_path,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
        text_encoder_type=backbone_type,
        text_encoder_context_length=context_length,
        device="cpu",
    )

    if args.load_dtype == "int8":
        # INT8 weight-only quantization (torchao) on nn.Linear weights.
        # Decoder FFN Linears run under autocast(enabled=False) in fp32, so
        # they are excluded from quantization to avoid dtype mismatch.
        from torchao.quantization import quantize_, Int8WeightOnlyConfig
        from sam3.model.decoder import TransformerDecoderLayer

        skip_modules = set()
        for name, mod in model.named_modules():
            if isinstance(mod, TransformerDecoderLayer):
                skip_modules.update({f"{name}.linear1", f"{name}.linear2"})

        n_quant = 0

        def filter_fn(mod, fqn):
            nonlocal n_quant
            # Exact nn.Linear only: MultiheadAttention's out_proj is a Linear
            # subclass (NonDynamicallyQuantizableLinear) whose fused path calls
            # aten.to on the weight, unsupported by Int8Tensor.
            if type(mod) is torch.nn.Linear and fqn not in skip_modules:
                n_quant += 1
                return True
            return False

        quantize_(model, Int8WeightOnlyConfig(), filter_fn=filter_fn)
        print(f"INT8-quantized {n_quant} Linear layers (kept {len(skip_modules)} decoder-FFN Linears unquantized)")
    else:
        load_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.load_dtype]
        if load_dtype != torch.float32:
            # TransformerDecoderLayer.forward_ffn (sam3/model/decoder.py) intentionally
            # disables autocast and runs its FFN Linear layers in fp32, so their
            # weights must stay fp32 to avoid dtype mismatch with fp32 activations.
            from sam3.model.decoder import TransformerDecoderLayer

            fp32_keep = set()
            for name, mod in model.named_modules():
                if isinstance(mod, TransformerDecoderLayer):
                    fp32_keep.update(f"{name}.{pn}" for pn, _ in mod.named_parameters())

            n_cast = n_keep = 0
            for name, p in model.named_parameters():
                if p.dim() >= 2 and torch.is_floating_point(p):
                    if name in fp32_keep:
                        n_keep += 1  # already fp32
                    else:
                        p.data = p.data.to(load_dtype)
                        n_cast += 1
            print(f"Casted {n_cast} weight tensors to {args.load_dtype} (kept {n_keep} decoder-FFN tensors in fp32)")
    model = model.to(device)

    processor = Sam3Processor(model, device=device, confidence_threshold=args.confidence_threshold)

    image = Image.open(args.image).convert("RGB")
    print(f"Image: {args.image} ({image.size[0]}x{image.size[1]})")
    print(f"Prompt: '{args.prompt}'")

    dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    with dtype_ctx:
        state = processor.set_image(image)
        state = processor.set_text_prompt(args.prompt, state)

    if "scores" in state and len(state["scores"]) > 0:
        print(f"Detections: {len(state['scores'])}, scores: {state['scores'].tolist()}")
    else:
        print("No detections found.")

    plot_results(image, state)
    plt.suptitle(
        f"{backbone_type} (ctx={context_length}) | Prompt: '{args.prompt}'",
        fontsize=12,
    )
    plt.savefig(args.output, bbox_inches="tight", dpi=150)
    print(f"Saved: {args.output}")

    if device == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Peak VRAM: {peak_mb:.1f} MiB")

    if args.seg:
        save_individual_masks(state, image, args.seg)


if __name__ == "__main__":
    main()
