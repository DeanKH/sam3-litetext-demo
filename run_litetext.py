#!/usr/bin/env python3
"""SAM3-LiteText inference: image + text prompt -> segmentation mask."""

import argparse
import os
import re
import time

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


_PREQUANT_KEY = "_prequant_meta"


def save_quantized_checkpoint(model, path, load_dtype, backbone_type=None, context_length=None):
    """Save converted model state_dict with metadata for --load-dtype prequantized."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    sd = model.state_dict()
    # detach to drop gradient info; keep torchao Int8Tensor/NF4Tensor as-is
    sd = {k: v.detach().clone() if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
    meta = {"load_dtype": load_dtype}
    if backbone_type:
        meta["backbone_type"] = backbone_type
    if context_length:
        meta["context_length"] = context_length
    torch.save({_PREQUANT_KEY: meta, "model": sd}, path)
    size_mb = os.path.getsize(path) / 1024**2
    print(f"Saved prequantized checkpoint: {path} ({size_mb:.1f} MiB)")


def try_load_prequantized_meta(path):
    """Return embedded {_PREQUANT_KEY: {...}} dict if checkpoint was saved by us, else None."""
    try:
        with open(path, "rb") as f:
            ckpt = torch.load(f, map_location="meta", weights_only=False)
        if isinstance(ckpt, dict) and _PREQUANT_KEY in ckpt:
            return ckpt[_PREQUANT_KEY]
    except Exception:
        pass
    return None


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
        choices=["float32", "bfloat16", "float16", "int8", "int4", "prequantized", "int8-dequant"],
        help=(
            "Model weight dtype on load: fp32 (default), bf16/fp16 cast, int8/int4 weight-only "
            "quantization (torchao, dequantizes every forward), prequantized (checkpoint saved "
            "with --save-quantized, loaded as-is), or int8-dequant (load INT8 checkpoint but "
            "dequantize ONCE at load time into bf16 weights: full inference speed with small "
            "checkpoint on disk)."
        ),
    )
    p.add_argument(
        "--save-quantized",
        default=None,
        metavar="PATH",
        help="After quantization/casting, save the converted model state_dict to PATH (reload later with --checkpoint PATH --load-dtype prequantized)",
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

    # Detect prequantized checkpoint: either explicitly requested via
    # --load-dtype prequantized, or auto-detected from embedded metadata.
    prequant_meta = try_load_prequantized_meta(checkpoint_path)
    if args.load_dtype in ("prequantized", "int8-dequant") and prequant_meta is None:
        raise SystemExit(
            f"{checkpoint_path} is not a prequantized checkpoint "
            f"(no {_PREQUANT_KEY} metadata). Save one first with --save-quantized."
        )
    if prequant_meta is not None:
        # Metadata records the exact backbone/ctx the tensors were built with,
        # overriding filename-based detection (which may guess wrong).
        if args.backbone_type is None and "backbone_type" in prequant_meta:
            backbone_type = prequant_meta["backbone_type"]
        if args.context_length is None and "context_length" in prequant_meta:
            context_length = prequant_meta["context_length"]
        if args.load_dtype not in ("prequantized", "int8-dequant", prequant_meta.get("load_dtype", "?")):
            # Auto-switch so users can point --checkpoint at the .pt directly.
            print(f"Detected prequantized checkpoint (saved as {prequant_meta.get('load_dtype')}); skipping re-conversion")
            args.load_dtype = "prequantized"
        else:
            print(f"Using prequantized checkpoint (saved as {prequant_meta.get('load_dtype')})")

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
    else:
        if args.load_dtype in ("int4", "prequantized", "int8-dequant"):
            if args.load_dtype == "int4":
                raise SystemExit("--load-dtype int4 requires CUDA (NF4 quantization runs on GPU)")
            raise SystemExit(f"--load-dtype {args.load_dtype} requires CUDA in this setup")

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=None if args.load_dtype in ("prequantized", "int8-dequant") else checkpoint_path,
        load_from_HF=False,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
        text_encoder_type=backbone_type,
        text_encoder_context_length=context_length,
        device="cpu",
    )

    if args.load_dtype in ("prequantized", "int8-dequant"):
        # Checkpoint carries converted tensors (Int8Tensor/NF4Tensor/bf16).
        # torchao tensor subclasses cannot go through load_state_dict's
        # copy_ path ('Parameter' object has no attribute 'tensor_data_names'),
        # so bypass the builder's _load_checkpoint and use assign=True.
        with open(checkpoint_path, "rb") as f:
            sd = torch.load(f, map_location="cpu", weights_only=False)["model"]
        if context_length < 77:
            model.backbone.language_backbone.set_context_length(context_length)
        if args.load_dtype == "int8-dequant":
            # Materialize INT8 tensors into plain bf16 weights ONCE at load
            # time: no per-forward dequantize overhead, while keeping the
            # small (1/3 size) INT8 checkpoint on disk.
            from sam3.model.decoder import TransformerDecoderLayer

            fp32_keep = set()
            for name, mod in model.named_modules():
                if isinstance(mod, TransformerDecoderLayer):
                    fp32_keep.update(f"{name}.{pn}" for pn, _ in mod.named_parameters())

            n_deq = n_cast = 0
            with torch.no_grad():
                for k, v in sd.items():
                    # NOTE: plain torch.Tensor also has a `dequantize` attr (legacy
                    # quantized-tensor API stub), so check by class name instead.
                    if type(v).__name__ in ("Int8Tensor", "NF4Tensor", "Int4PlainInt32Tensor"):
                        out_dtype = torch.float32 if k in fp32_keep else torch.bfloat16
                        sd[k] = v.dequantize(output_dtype=out_dtype)
                        n_deq += 1
                    elif isinstance(v, torch.Tensor) and v.dim() >= 2 and torch.is_floating_point(v):
                        if k not in fp32_keep:
                            sd[k] = v.to(torch.bfloat16)
                            n_cast += 1
            missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
            if missing or unexpected:
                print(f"int8-dequant load: missing={len(missing)} unexpected={len(unexpected)}")
            print(f"Loaded INT8 checkpoint and dequantized ONCE at load: {n_deq} tensors -> bf16/fp32, {n_cast} plain tensors cast to bf16")
        else:
            missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
            if missing or unexpected:
                print(f"prequantized load: missing={len(missing)} unexpected={len(unexpected)}")
            print("Loaded prequantized checkpoint (no re-conversion)")
    elif args.load_dtype in ("int8", "int4"):
        # Weight-only quantization (torchao) on exact nn.Linear weights.
        # Decoder FFN Linears run under autocast(enabled=False) in fp32, so
        # they are excluded to avoid dtype mismatch. MultiheadAttention's
        # out_proj (Linear subclass) is also excluded (Int8/Int4Tensor does
        # not support the fused aten.to call in MHA forward).
        # NOTE: Int4WeightOnlyConfig (int4 "plain") requires Meta's mslk
        # package, so int4 falls back to torchao's NF4Tensor via to_nf4().
        from sam3.model.decoder import TransformerDecoderLayer

        skip_modules = set()
        for name, mod in model.named_modules():
            if isinstance(mod, TransformerDecoderLayer):
                skip_modules.update({f"{name}.linear1", f"{name}.linear2"})

        n_quant = 0
        if args.load_dtype == "int8":
            from torchao.quantization import quantize_, Int8WeightOnlyConfig

            def filter_fn(mod, fqn):
                nonlocal n_quant
                # Exact nn.Linear only (see comment above)
                if type(mod) is torch.nn.Linear and fqn not in skip_modules:
                    n_quant += 1
                    return True
                return False

            quantize_(model, Int8WeightOnlyConfig(), filter_fn=filter_fn)
        else:
            from torchao.quantization import to_nf4

            # NF4 block divisibility: use block_size=32/scaler_block_size=32
            # so ViT MLP Linears (4736x1024 etc.) also qualify. Tiny or
            # oddly-shaped Linears are still kept in bf16 (negligible memory).
            MIN_NUMEL = 1 << 16
            BS = SBS = 32
            def _nf4_ok(w):
                return w.shape[0] % BS == 0 and w.shape[1] % BS == 0 and (w.shape[0] // BS) * (w.shape[1] // BS) % SBS == 0
            with torch.no_grad():
                for name, mod in model.named_modules():
                    if type(mod) is torch.nn.Linear and name not in skip_modules and mod.weight.numel() >= MIN_NUMEL and _nf4_ok(mod.weight):
                        # NF4 quantization runs on GPU (CPU path is very slow)
                        nf4 = to_nf4(mod.weight.data.to(torch.bfloat16).to(device), block_size=BS, scaler_block_size=SBS)
                        mod.weight = torch.nn.Parameter(nf4, requires_grad=False)
                        n_quant += 1
        print(f"{args.load_dtype.upper()}-quantized {n_quant} Linear layers (kept {len(skip_modules)} decoder-FFN Linears unquantized)")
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

    if args.save_quantized:
        model_to_save = model.cpu()
        save_quantized_checkpoint(
            model_to_save, args.save_quantized, args.load_dtype,
            backbone_type=backbone_type, context_length=context_length,
        )
        return

    processor = Sam3Processor(model, device=device, confidence_threshold=args.confidence_threshold)

    image = Image.open(args.image).convert("RGB")
    print(f"Image: {args.image} ({image.size[0]}x{image.size[1]})")
    print(f"Prompt: '{args.prompt}'")

    dtype_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad()
    if device == "cuda":
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()
    with dtype_ctx:
        state = processor.set_image(image)
        state = processor.set_text_prompt(args.prompt, state)
    if device == "cuda":
        torch.cuda.synchronize()
    t_inf = time.perf_counter() - t_inf0
    print(f"Inference (excl. model load): {t_inf*1000:.1f} ms")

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
    # add wait until pressing enter to close the window
    # input("Press Enter to exit...")

    