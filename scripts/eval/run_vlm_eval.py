"""Unified VLM evaluation runner for ERQA visual prompting ablations.

Features:
  - Supports 5 progressive modes: raw, som_full, grounding, local_som, self_check
  - Deterministic greedy decoding (do_sample=False, seed=42) for cross-GPU reproducibility
  - Single-24GB GPU friendly (BF16 default + optional --load_in_4bit)
  - Automatic JSONL checkpointing & --resume support
  - Built-in --mock mode for zero-GPU pipeline verification

Usage:
  python scripts/eval/run_vlm_eval.py --mode raw --mock
  python scripts/eval/run_vlm_eval.py --model qwen25_vl_7b --mode local_som --resume
  python scripts/eval/run_vlm_eval.py --model qwen25_vl_7b --mode self_check --load_in_4bit --resume
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.common.io_utils import (
    append_jsonl,
    load_config,
    load_env,
    load_samples,
    read_json,
    read_jsonl,
    resolve_data_path,
    set_seed,
)
from scripts.common.metrics import compute_accuracy_summary, extract_choice_letter, normalize_gt_answer
from scripts.hallucination.prompts import SYSTEM_PROMPT, build_user_prompt


def _load_optional_meta(path: Path) -> Dict[str, Any]:
    if path.exists():
        return read_json(path)
    return {}


def _select_images_for_mode(
    sample: Dict[str, Any],
    mode: str,
    seg_entry: Optional[Dict[str, Any]],
    grounding_entry: Optional[Dict[str, Any]],
    include_crop: bool = False,
) -> List[Image.Image]:
    """Select and open PIL images corresponding to the requested ablation mode."""
    rel_paths: List[str] = []

    if mode == "raw":
        rel_paths = list(sample["image_paths"])
    elif mode == "som_full":
        if seg_entry and seg_entry.get("images"):
            rel_paths = [x["output_rel_path"] for x in seg_entry["images"]]
        else:
            rel_paths = list(sample["image_paths"])
    elif mode == "grounding":
        if grounding_entry and grounding_entry.get("images"):
            for x in grounding_entry["images"]:
                rel_paths.append(x["boxed_rel_path"])
                if include_crop and x.get("crop_rel_path"):
                    rel_paths.append(x["crop_rel_path"])
        else:
            rel_paths = list(sample["image_paths"])
    elif mode in ("local_som", "self_check"):
        if seg_entry and seg_entry.get("images"):
            rel_paths = [x["output_rel_path"] for x in seg_entry["images"]]
        elif grounding_entry and grounding_entry.get("images"):
            rel_paths = [x["boxed_rel_path"] for x in grounding_entry["images"]]
        else:
            rel_paths = list(sample["image_paths"])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    loaded: List[Image.Image] = []
    for rp in rel_paths:
        abs_p = resolve_data_path(rp)
        if not abs_p.exists():
            raise FileNotFoundError(
                f"Required visual prompt image missing: {abs_p}. "
                f"Ensure preprocessing for mode `{mode}` has been run or synced."
            )
        loaded.append(Image.open(abs_p).convert("RGB"))
    return loaded


def _mock_predict(qid: str, gt: str, mode: str) -> str:
    """Deterministic mock predictor mimicking realistic ablation trends for smoke tests."""
    h = int(hashlib.md5(f"{qid}_{mode}".encode("utf-8")).hexdigest(), 16) % 100
    # Illustrative synthetic accuracies: raw ~58%, som_full ~50% (overload), grounding ~67%, local_som ~75%, self_check ~83%
    target_acc = {
        "raw": 58,
        "som_full": 50,
        "grounding": 67,
        "local_som": 75,
        "self_check": 83,
    }.get(mode, 60)

    choices = ["A", "B", "C", "D"]
    if h < target_acc:
        pred = gt
    else:
        wrongs = [c for c in choices if c != gt]
        pred = wrongs[h % len(wrongs)]
    return f"[MOCK {mode}] Visual analysis complete. Final Answer: {pred}"


class Qwen25VLRunner:
    """Inference wrapper for Qwen2.5-VL-7B-Instruct (supports multi-image & optional 4-bit)."""

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 256,
        load_in_4bit: bool = False,
        max_pixels: int = 512 * 28 * 28,
    ):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        except ImportError:
            from transformers import AutoModelForImageTextToText as ModelCls

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

        print(
            f"Loading VLM: {model_path} "
            f"(load_in_4bit={load_in_4bit}, dtype={compute_dtype}, max_pixels={max_pixels})"
        )
        kwargs: Dict[str, Any] = {
            "device_map": "cuda:0" if torch.cuda.is_available() else "cpu",
            "attn_implementation": "sdpa",
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = compute_dtype

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                min_pixels=256 * 28 * 28,
                max_pixels=max_pixels,
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(model_path)
        try:
            self.model = ModelCls.from_pretrained(model_path, **kwargs)
        except Exception:
            kwargs.pop("attn_implementation", None)
            self.model = ModelCls.from_pretrained(model_path, **kwargs)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, images: List[Image.Image], system_prompt: str, user_prompt: str) -> str:
        import torch

        content: List[Dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": user_prompt})
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt_text],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = output_ids[:, inputs.input_ids.shape[1] :]
        text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        del inputs, output_ids, gen_ids
        if len(images) >= 3 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return text


def main() -> None:
    load_env()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Run ERQA VLM evaluation across visual prompting modes.")
    parser.add_argument("--model", type=str, default="qwen25_vl_7b", help="Model key in configs/eval_config.yaml")
    parser.add_argument("--model_tag", type=str, default=None, help="Short tag for output filenames")
    parser.add_argument(
        "--mode",
        type=str,
        default="raw",
        choices=["raw", "som_full", "grounding", "local_som", "self_check"],
    )
    parser.add_argument("--som_density", type=str, default="dense", choices=["sparse", "dense"])
    parser.add_argument("--include_crop", action="store_true", help="Append Top-1 zoom-in crop in grounding mode")
    parser.add_argument("--load_in_4bit", action="store_true", help="Enable 4-bit quantization for <20GB VRAM")
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=512 * 28 * 28,
        help="Max pixels per image for Qwen2.5-VL processor (prevents OOM on 4-image 4MP samples)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N samples (0 = all)")
    parser.add_argument("--resume", action="store_true", help="Skip already evaluated question_ids")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline smoke test without GPU")
    args = parser.parse_args()

    set_seed(cfg["project"]["seed"])
    samples = load_samples()
    if args.limit > 0:
        samples = samples[: args.limit]

    model_tag = args.model_tag or ("mock-vlm" if args.mock else args.model.replace("_", "-"))
    out_jsonl = REPO_ROOT / "results" / f"preds_{model_tag}_{args.mode}.jsonl"

    done_ids = set()
    if args.resume and out_jsonl.exists():
        existing = read_jsonl(out_jsonl)
        done_ids = {r["question_id"] for r in existing}
        print(f"Resuming: {len(done_ids)} samples already completed in {out_jsonl.name}")
    elif out_jsonl.exists() and not args.resume:
        out_jsonl.unlink()

    # Load optional preprocessing metadata
    grounding_meta = _load_optional_meta(REPO_ROOT / "results" / "meta" / "grounding_boxes.json")
    seg_key = f"som_{args.som_density}" if args.mode == "som_full" else "local_som"
    seg_meta = _load_optional_meta(REPO_ROOT / "results" / "meta" / f"seg_meta_{seg_key}.json")

    runner = None
    if not args.mock:
        m_cfg = cfg["models"][args.model]
        model_path = os.environ.get(m_cfg.get("env_override", ""), "") or m_cfg["hf_id"]
        runner = Qwen25VLRunner(
            model_path=model_path,
            max_new_tokens=int(m_cfg.get("max_new_tokens", 256)),
            load_in_4bit=args.load_in_4bit,
            max_pixels=args.max_pixels,
        )

    for sample in tqdm(samples, desc=f"Eval [{model_tag} | {args.mode}]"):
        qid = sample["question_id"]
        if qid in done_ids:
            continue

        t0 = time.time()
        g_entry = grounding_meta.get(qid)
        s_entry = seg_meta.get(qid)
        images = _select_images_for_mode(
            sample,
            args.mode,
            seg_entry=s_entry,
            grounding_entry=g_entry,
            include_crop=args.include_crop,
        )
        user_prompt = build_user_prompt(
            sample["question"],
            mode=args.mode,
            grounding_entry=g_entry,
            seg_entry=s_entry,
        )
        gt = normalize_gt_answer(sample["answer"])

        if args.mock:
            raw_resp = _mock_predict(qid, gt, args.mode)
        else:
            raw_resp = runner.generate(images, SYSTEM_PROMPT, user_prompt)

        pred = extract_choice_letter(raw_resp)
        rec = {
            "question_id": qid,
            "question_type": sample.get("question_type", "Other"),
            "mode": args.mode,
            "model_tag": model_tag,
            "gt_answer": gt,
            "pred_answer": pred,
            "is_correct": pred == gt,
            "raw_response": raw_resp,
            "latency_sec": round(time.time() - t0, 3),
        }
        append_jsonl(out_jsonl, rec)

    all_recs = read_jsonl(out_jsonl)
    summary = compute_accuracy_summary(all_recs)
    print(f"\n[{model_tag} | {args.mode}] Overall Acc: {summary['accuracy']:.2f}% "
          f"({summary['correct']}/{summary['total']}, unknown={summary['unknown']})")
    for qtype, info in summary["by_question_type"].items():
        print(f"  - {qtype}: {info['accuracy']:.2f}% ({info['correct']}/{info['count']})")


if __name__ == "__main__":
    main()
