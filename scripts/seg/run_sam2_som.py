"""Semantic segmentation (SAM 2.1) Set-of-Mark (SoM) visual prompt generator.

Modes
-----
som_sparse : full-image SoM, at most 12 masks
som_dense  : full-image SoM, at most 35 masks
local_som  : ROI-restricted SoM guided by results/meta/grounding_boxes.json
all        : one SAM2 forward pass per image, then render all three modes from the
             *same* candidate pool (recommended: guarantees a shared pool)

Experiment definition (S1)
--------------------------
Both full-image densities share one SAM2 automatic-mask-generation pool
(``points_per_crop`` identical); they differ only in how many masks are retained.
Selection is deterministic: area desc, then top-left y/x, then original order.
12 / 35 are upper bounds, never padded.

Failure policy (no silent fallback)
-----------------------------------
- missing grounding JSON / missing sample / missing image / img_idx mismatch -> raise
- zero detections                    -> status=no_detection, image written without marks
- detections but no valid mask       -> status=no_valid_mask, image written without marks
- empty SAM2 pool                    -> status=empty_pool, image written without marks
Rectangular "pseudo masks" are never fabricated.

Usage
-----
  python scripts/seg/run_sam2_som.py --mode som_dense
  python scripts/seg/run_sam2_som.py --mode all --limit 20 --sample_ids_file ...
  python scripts/seg/run_sam2_som.py --mode local_som --grounding_meta ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.common.io_utils import (  # noqa: E402
    get_data_dir,
    load_config,
    load_env,
    load_samples,
    read_json,
    resolve_data_path,
    set_seed,
    write_json,
)
from scripts.seg.som_core import (  # noqa: E402
    DENSE_MAX_MASKS,
    MIN_MASK_AREA,
    POOL_POINTS_PER_BATCH,
    POOL_POINTS_PER_CROP,
    ROI_MIN_MASK_FRACTION,
    SPARSE_MAX_MASKS,
    RenderStats,
    SegContractError,
    as_binary_mask,
    boxes_to_roi,
    build_meta_entry,
    filter_masks_by_roi,
    nearest_roi_box,
    overlap_stats,
    overlay_som,
    roi_overlap_fractions,
    select_masks,
)

MODES = ("som_sparse", "som_dense", "local_som")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_grounding(path: Path, allow_synthetic: bool = False) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"local_som requires grounding boxes at {path}. "
            "Run scripts/grounding/run_grounding.py first (do not substitute fake boxes)."
        )
    data = read_json(path)
    if not isinstance(data, dict) or not data:
        raise SegContractError(f"grounding metadata at {path} is empty or malformed")
    meta = data.get("_meta") or {}
    if meta.get("synthetic") and not allow_synthetic:
        raise SegContractError(
            f"grounding file {path} is marked SYNTHETIC. Formal runs must use real "
            "GroundingDINO output; pass --allow_synthetic_grounding only for mechanism tests."
        )
    return data


def grounding_image_entry(
    grounding: Dict[str, Any], question_id: str, img_idx: int, width: int, height: int
) -> Tuple[List[List[float]], List[Tuple[int, int, int, int]]]:
    """Return (boxes_norm, boxes_px) for one image, enforcing qid/img_idx consistency."""
    if question_id not in grounding:
        raise SegContractError(f"grounding_boxes.json has no entry for question_id={question_id!r}")
    images = grounding[question_id].get("images")
    if not isinstance(images, list):
        raise SegContractError(f"grounding entry for {question_id!r} has no 'images' list")

    match = None
    for entry in images:
        if int(entry.get("img_idx", -1)) == int(img_idx):
            match = entry
            break
    if match is None:
        raise SegContractError(
            f"grounding entry for {question_id!r} has no img_idx={img_idx} "
            f"(available: {[e.get('img_idx') for e in images]})"
        )

    gw, gh = match.get("width"), match.get("height")
    if gw is not None and int(gw) != width:
        raise SegContractError(f"{question_id}/{img_idx}: grounding width {gw} != image width {width}")
    if gh is not None and int(gh) != height:
        raise SegContractError(f"{question_id}/{img_idx}: grounding height {gh} != image height {height}")

    dets = match.get("detections") or []
    boxes_norm = [d.get("bbox_xyxy_norm") for d in dets]
    boxes_norm = [b for b in boxes_norm if b is not None]
    if boxes_norm:
        _, boxes_px = boxes_to_roi(boxes_norm, width, height)
    else:
        boxes_px = []
    return boxes_norm, boxes_px


def build_generator(model_id: str, device: str, cpu: bool, dtype_arg: str = "auto"):
    import torch
    from transformers import pipeline

    if model_id.endswith(".pt"):
        raise SegContractError(
            f"model_id={model_id!r} looks like an official SAM2 .pt checkpoint. "
            "This script uses the Hugging Face transformers mask-generation pipeline; "
            "a .pt checkpoint is not interchangeable without conversion."
        )
    use_cuda = (not cpu) and device != "cpu" and torch.cuda.is_available()
    device_index = 0 if use_cuda else -1
    if (not use_cuda) or dtype_arg == "float32":
        dtype = torch.float32
    else:
        dtype = torch.float16
    t0 = time.time()
    pipe = pipeline("mask-generation", model=model_id, device=device_index, dtype=dtype)
    load_sec = time.time() - t0
    print(f"[seg] pipeline loaded model={model_id} device={'cuda:0' if use_cuda else 'cpu'} "
          f"dtype={dtype} in {load_sec:.2f}s")
    return pipe, use_cuda, load_sec


def generate_pool(pipe, image: Image.Image, points_per_crop: int, points_per_batch: int,
                  pred_iou_thresh: float, stability_score_thresh: float,
                  crops_n_layers: int = 0):
    """One SAM2 automatic mask generation pass; returns valid boolean masks."""
    out = pipe(image, points_per_crop=points_per_crop, points_per_batch=points_per_batch,
               crops_n_layers=crops_n_layers,
               pred_iou_thresh=pred_iou_thresh, stability_score_thresh=stability_score_thresh)
    masks = out.get("masks", [])
    pool: List[np.ndarray] = []
    for m in masks:
        mm = as_binary_mask(m, shape=(image.size[1], image.size[0]))  # raise, never silently resize
        if int(mm.sum()) >= MIN_MASK_AREA:
            pool.append(mm)
    return pool


def save_image(img: Image.Image, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=quality)


def save_original(src: Path, out_abs: Path, img: Image.Image, quality: int) -> str:
    """No-overlay case: keep the original JPEG bytes (no generation loss) when possible."""
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copyfile(src, out_abs)
        return "copy_original_bytes"
    img.save(out_abs, format="JPEG", quality=quality)
    return "reencoded_original"


def _file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def pool_signature(model_fingerprint: str, crops_n_layers: int, points_per_crop: int,
                   pred_iou_thresh: float, stability_score_thresh: float) -> Dict[str, Any]:
    return {
        "model": str(model_fingerprint),
        "crops_n_layers": int(crops_n_layers),
        "points_per_crop": int(points_per_crop),
        "pred_iou_thresh": float(pred_iou_thresh),
        "stability_score_thresh": float(stability_score_thresh),
        "min_mask_area": int(MIN_MASK_AREA),
    }


def model_fingerprint(model_id: str) -> str:
    """Identity of the segmentation model (weights sha256 when a local HF dir is used)."""
    p = Path(model_id)
    weights = p / "model.safetensors"
    if p.is_dir() and weights.exists():
        return f"{model_id}::sha256:{_file_sha256(weights)}"
    return str(model_id)


def save_pool(path: Path, pool: Sequence[np.ndarray], shape: Tuple[int, int],
              signature: Dict[str, Any], image_sha: str) -> None:
    """Persist a candidate pool as packed bits (small: ~1 bit/pixel/mask, compressed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"m{i}": np.packbits(np.asarray(m, bool).reshape(-1)) for i, m in enumerate(pool)}
    np.savez_compressed(
        path,
        shape=np.asarray(shape, dtype=np.int64),
        count=np.asarray([len(pool)], dtype=np.int64),
        signature=np.asarray(json.dumps(signature, sort_keys=True)),
        image_sha=np.asarray(image_sha),
        **arrays,
    )


def load_pool(path: Path, shape: Tuple[int, int], signature: Dict[str, Any],
              image_sha: str) -> List[np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"persisted pool not found: {path}")
    z = np.load(path, allow_pickle=False)
    if tuple(int(x) for x in z["shape"]) != tuple(shape):
        raise SegContractError(f"{path}: pool shape {tuple(z['shape'])} != image {shape}")
    if str(z["signature"]) != json.dumps(signature, sort_keys=True):
        raise SegContractError(f"{path}: pool was generated with different parameters")
    if str(z["image_sha"]) != image_sha:
        raise SegContractError(f"{path}: pool belongs to a different image")
    h, w = shape
    n = int(z["count"][0])
    return [np.unpackbits(z[f"m{i}"], count=h * w).reshape(h, w).astype(bool) for i in range(n)]


def build_pool_source(pool_dir: Path, backend: str, dtype: str, model_fp: str,
                      signature: Dict[str, Any]) -> Dict[str, Any]:
    """Provenance manifest for a pool directory (backend/dtype are not in the npz signature)."""
    files = {p.name: _file_sha256(p) for p in sorted(Path(pool_dir).glob("*.npz"))}
    return {
        "schema": "s2-pool-source-v1",
        "created_at": _now(),
        "backend": backend,
        "dtype": dtype,
        "model_fingerprint": model_fp,
        "signature": signature,
        "n_files": len(files),
        "files": files,
    }


def write_pool_source(pool_dir: Path, backend: str, dtype: str, model_fp: str,
                      signature: Dict[str, Any]) -> Path:
    d = build_pool_source(pool_dir, backend, dtype, model_fp, signature)
    out = Path(pool_dir) / "pool_source.json"
    out.write_text(json.dumps(d, indent=2, sort_keys=True))
    return out


def main() -> None:
    load_env()
    cfg = load_config()
    seg_cfg = cfg["visual_prompting"]["seg"]
    jpeg_quality = int(cfg["dataset"].get("jpeg_quality", 88))

    parser = argparse.ArgumentParser(description="Generate SAM 2.1 SoM visual prompts.")
    parser.add_argument("--mode", required=True,
                        choices=list(MODES) + ["all", "both"],
                        help="'both' generates som_sparse+som_dense from one pool and needs no grounding JSON.")
    parser.add_argument("--model_id", type=str, default=os.environ.get("SAM2_MODEL_PATH", seg_cfg["model_id"]))
    parser.add_argument("--alpha", type=float, default=float(seg_cfg["overlay_alpha"]))
    parser.add_argument("--grounding_meta", type=str,
                        default=str(REPO_ROOT / "results/meta/grounding_boxes.json"))
    parser.add_argument("--allow_synthetic_grounding", action="store_true",
                        help="Allow a grounding file marked synthetic; NEVER use for formal results.")
    parser.add_argument("--meta_out", type=str, default=None,
                        help="Override metadata output path (pilot runs must NOT touch results/meta).")
    parser.add_argument("--audit_json", type=str, default=None,
                        help="Diagnostic dump; defaults to ${PROJ_DATA_DIR}/cache/seg/audit/seg_audit_<mode>.json")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N selected samples")
    parser.add_argument("--sample_ids", type=str, default=None, help="Comma-separated question_ids")
    parser.add_argument("--sample_ids_file", type=str, default=None, help="JSON list of question_ids")
    parser.add_argument("--max_masks", type=int, default=0, help="Override per-density cap (diagnostics only)")
    parser.add_argument("--points_per_crop", type=int, default=POOL_POINTS_PER_CROP)
    parser.add_argument("--points_per_batch", type=int, default=POOL_POINTS_PER_BATCH)
    parser.add_argument("--crops_n_layers", type=int, default=0,
                        help="SAM2 crop layers (formal runs: 0).")
    parser.add_argument("--pred_iou_thresh", type=float, default=0.88,
                        help="SAM2 mask quality threshold (pipeline default 0.88).")
    parser.add_argument("--stability_score_thresh", type=float, default=0.95,
                        help="SAM2 stability threshold (pipeline default 0.95).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "float32"],
                        help="CUDA dtype; float32 avoids the torchvision NMS fp16 dtype bug.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is visible")
    parser.add_argument("--save_pools", type=str, default=None,
                        help="Persist candidate pools as .npz for later local_som runs.")
    parser.add_argument("--use_pools", type=str, default=None,
                        help="Reuse persisted pools (skips SAM2 model loading entirely).")
    parser.add_argument("--resume", action="store_true",
                        help="Resume: load existing pools where valid, generate missing ones, keep existing images, rebuild full metadata.")
    parser.add_argument("--pool_manifest", type=str, default=None,
                        help="pool_source.json to verify pool provenance (backend/dtype + per-file sha256).")
    parser.add_argument("--expect_pool_backend", type=str, default=None, choices=["cuda", "cpu"],
                        help="Require the pool manifest backend to match (generation device).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=int(cfg["project"].get("seed", 42)))
    args = parser.parse_args()

    set_seed(args.seed)
    samples = load_samples()
    data_dir = get_data_dir()

    if args.sample_ids_file:
        ids = json.loads(Path(args.sample_ids_file).read_text())
        ids = [str(x) for x in ids]
    elif args.sample_ids:
        ids = [x.strip() for x in args.sample_ids.split(",") if x.strip()]
    else:
        ids = None
    if ids is not None:
        wanted = set(ids)
        samples = [s for s in samples if s["question_id"] in wanted]
        found = {s["question_id"] for s in samples}
        missing = wanted - found
        if missing:
            raise SegContractError(f"requested question_ids not in frozen manifest: {sorted(missing)}")
    if args.limit > 0:
        samples = samples[: args.limit]
    if not samples:
        raise SegContractError("no samples selected")

    if args.mode == "all":
        modes = list(MODES)
    elif args.mode == "both":
        modes = ["som_sparse", "som_dense"]
    else:
        modes = [args.mode]
    grounding: Optional[Dict[str, Any]] = None
    if "local_som" in modes:
        grounding = load_grounding(Path(args.grounding_meta), args.allow_synthetic_grounding)

    if args.use_pools:
        pipe, used_cuda, load_sec = None, False, 0.0
        print(f"[seg] reusing persisted pools from {args.use_pools} (no model load)")
    else:
        pipe, used_cuda, load_sec = build_generator(args.model_id, args.device, args.cpu, args.dtype)
        if used_cuda:
            import torch
            torch.cuda.reset_peak_memory_stats()

    model_fp = model_fingerprint(args.model_id)
    manifest_hashes: Dict[str, str] = {}
    if args.pool_manifest:
        m = read_json(Path(args.pool_manifest))
        if args.expect_pool_backend and m.get("backend") != args.expect_pool_backend:
            raise SegContractError(
                f"pool manifest backend={m.get('backend')!r} != expected {args.expect_pool_backend!r}")
        manifest_hashes = m.get("files", {}) or {}
        print(f"[seg] pool manifest: backend={m.get('backend')} dtype={m.get('dtype')} "
              f"files={len(manifest_hashes)}")

    meta: Dict[str, Dict[str, List[Dict[str, Any]]]] = {m: {} for m in modes}
    audit: Dict[str, Any] = {
        "schema": "s1-seg-audit-v1",
        "created_at": _now(),
        "mode": args.mode,
        "model_id": args.model_id,
        "model_fingerprint": model_fp,
        "device": "cuda" if used_cuda else "cpu",
        "dtype": args.dtype,
        "model_load_sec": round(load_sec, 3),
        "points_per_crop": args.points_per_crop,
        "points_per_batch": args.points_per_batch,
        "crops_n_layers": args.crops_n_layers,
        "pred_iou_thresh": args.pred_iou_thresh,
        "stability_score_thresh": args.stability_score_thresh,
        "sparse_max_masks": int(args.max_masks or SPARSE_MAX_MASKS),
        "dense_max_masks": int(args.max_masks or DENSE_MAX_MASKS),
        "min_mask_area": MIN_MASK_AREA,
        "roi_min_mask_fraction": ROI_MIN_MASK_FRACTION,
        "jpeg_quality": jpeg_quality,
        "save_pools": args.save_pools,
        "use_pools": args.use_pools,
        "resume": bool(args.resume),
        "samples": {},
        "errors": [],
    }

    infer_times: List[float] = []
    for sample in tqdm(samples, desc=f"Seg [{args.mode}]"):
        qid = sample["question_id"]
        audit["samples"][qid] = []

        for img_idx, rel_img in enumerate(sample["image_paths"]):
            src = resolve_data_path(rel_img)
            if not src.exists():
                raise FileNotFoundError(f"{qid}/{img_idx}: image missing at {src}")
            img = Image.open(src).convert("RGB")
            width, height = img.size

            t_inf = time.time()
            image_sha = _file_sha256(src)
            signature = pool_signature(model_fp, args.crops_n_layers, args.points_per_crop,
                                       args.pred_iou_thresh, args.stability_score_thresh)
            pool_dir = args.use_pools or args.save_pools
            pool_path = Path(pool_dir) / f"{qid}_{img_idx}.npz" if pool_dir else None
            pool_reused = False
            if pool_path is not None and manifest_hashes:
                name = pool_path.name
                if name not in manifest_hashes:
                    raise SegContractError(f"{pool_path}: not listed in pool manifest")
                if _file_sha256(pool_path) != manifest_hashes[name]:
                    raise SegContractError(f"{pool_path}: sha256 does not match pool manifest")
            if pool_path is not None and pool_path.exists():
                pool = load_pool(pool_path, (height, width), signature, image_sha)
                infer_sec = 0.0
                pool_reused = True
            elif args.use_pools and not args.resume:
                raise FileNotFoundError(f"persisted pool not found: {pool_path}")
            elif pipe is None:
                raise FileNotFoundError(
                    f"persisted pool missing at {pool_path} and no model is loaded (--use_pools); "
                    "re-run without --use_pools or with a valid pool directory."
                )
            else:
                pool = generate_pool(pipe, img, args.points_per_crop, args.points_per_batch,
                                     args.pred_iou_thresh, args.stability_score_thresh,
                                     args.crops_n_layers)
                infer_sec = time.time() - t_inf
                if args.save_pools:
                    save_pool(pool_path, pool, (height, width), signature, image_sha)
            if not pool_reused:
                infer_times.append(infer_sec)

            for mode in modes:
                out_rel = f"cache/seg/{mode}/{qid}_{img_idx}.jpg"
                out_abs = data_dir / out_rel
                skip_save = out_abs.exists() and not args.overwrite

                status = "ok"
                stats = RenderStats(0, 0.0)
                boxes_norm: List[List[float]] = []
                boxes_px: List[Tuple[int, int, int, int]] = []
                overlap_fractions: List[float] = []
                pool_roi_fractions: List[float] = []
                ov = overlap_stats([])
                t_ren = time.time()

                if mode in ("som_sparse", "som_dense"):
                    cap = args.max_masks or (SPARSE_MAX_MASKS if mode == "som_sparse" else DENSE_MAX_MASKS)
                    selected = select_masks(pool, cap)
                    ov = overlap_stats(selected)
                    if not selected:
                        status = "empty_pool" if not pool else "no_valid_mask"
                        rendered_img = img
                        stats = RenderStats(0, 0.0)
                    else:
                        rendered_img, stats = overlay_som(
                            img, selected, alpha=args.alpha,
                            draw_labels=bool(seg_cfg.get("draw_som_labels", True)),
                        )
                        if stats.num_rendered == 0:
                            status = "no_valid_mask"
                else:  # local_som
                    boxes_norm, boxes_px = grounding_image_entry(
                        grounding, qid, img_idx, width, height
                    )
                    if not boxes_norm:
                        status = "no_detection"
                        rendered_img = img
                    else:
                        roi, _ = boxes_to_roi(boxes_norm, width, height)
                        pool_roi_fractions = roi_overlap_fractions(pool, roi)
                        kept, overlap_fractions = filter_masks_by_roi(pool, roi)
                        ov = overlap_stats(kept)
                        if not kept:
                            status = "no_valid_mask"
                            rendered_img = img
                        else:
                            clip_boxes = [nearest_roi_box(m, boxes_px) for m in kept]
                            rendered_img, stats = overlay_som(
                                img, kept, alpha=args.alpha,
                                draw_labels=bool(seg_cfg.get("draw_som_labels", True)),
                                label_clip_boxes=clip_boxes,
                            )
                            if stats.num_rendered == 0:
                                status = "no_valid_mask"

                render_sec = time.time() - t_ren
                if skip_save:
                    output_mode = "kept_existing"
                elif stats.num_rendered == 0:
                    output_mode = save_original(src, out_abs, rendered_img, jpeg_quality)
                else:
                    save_image(rendered_img, out_abs, jpeg_quality)
                    output_mode = "rendered"

                entry = build_meta_entry(img_idx, out_rel, mode, stats)
                meta[mode].setdefault(qid, {"mode": mode, "images": []})["images"].append(entry)

                audit["samples"][qid].append({
                    "mode": mode,
                    "img_idx": int(img_idx),
                    "status": status,
                    "width": width,
                    "height": height,
                    "pool_size": len(pool),
                    "rendered": stats.num_rendered,
                    "dropped_small": stats.dropped_small,
                    "areas": stats.areas,
                    "coverage_ratio": stats.coverage_ratio,
                    "overlap": ov,
                    "detections": len(boxes_norm),
                    "boxes_px": boxes_px,
                    "overlap_fractions": overlap_fractions,
                    "roi_overlap_top10": sorted(pool_roi_fractions, reverse=True)[:10],
                    "roi_candidates_over_threshold": int(
                        sum(f >= ROI_MIN_MASK_FRACTION for f in pool_roi_fractions)
                    ),
                    "infer_sec": round(infer_sec, 3),
                    "render_sec": round(render_sec, 3),
                    "output_rel_path": out_rel,
                    "output_mode": output_mode,
                    "pool_reused": pool_reused,
                    "image_sha256": image_sha,
                })

    if args.save_pools:
        sig = pool_signature(model_fp, args.crops_n_layers, args.points_per_crop,
                             args.pred_iou_thresh, args.stability_score_thresh)
        run_dtype = "float16" if (used_cuda and args.dtype != "float32") else "float32"
        src_path = write_pool_source(Path(args.save_pools), "cuda" if used_cuda else "cpu",
                                     run_dtype, model_fp, sig)
        print(f"[seg] wrote pool provenance {src_path}")

    gpu_peak_mb = None
    if used_cuda:
        import torch
        gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        audit["gpu_peak_mb"] = gpu_peak_mb
    audit["infer_sec_total"] = round(float(np.sum(infer_times)), 3) if infer_times else 0.0
    audit["infer_sec_mean"] = round(float(np.mean(infer_times)), 3) if infer_times else 0.0
    audit["finished_at"] = _now()

    for mode in modes:
        meta_path = Path(args.meta_out) if args.meta_out and len(modes) == 1 else None
        if meta_path is None:
            meta_path = REPO_ROOT / "results" / "meta" / f"seg_meta_{mode}.json"
        if args.meta_out and len(modes) > 1:
            base = Path(args.meta_out)
            meta_path = base.with_name(f"{base.stem}_{mode}{base.suffix}")
        write_json(meta_path, meta[mode])
        print(f"[seg] wrote {meta_path} ({len(meta[mode])} questions)")

        if args.audit_json:
            audit_path = Path(args.audit_json)
            if len(modes) > 1:
                audit_path = audit_path.with_name(f"{audit_path.stem}_{mode}{audit_path.suffix}")
        else:
            audit_path = data_dir / "cache/seg/audit" / f"seg_audit_{mode}.json"
        audit_mode = dict(audit)
        audit_mode["samples"] = {
            qid: [e for e in entries if e["mode"] == mode] for qid, entries in audit["samples"].items()
        }
        write_json(audit_path, audit_mode)
        print(f"[seg] wrote {audit_path}")

    # console summary
    for mode in modes:
        entries = [e for qs in meta[mode].values() for e in qs["images"]]
        nums = [e["num_masks"] for e in entries]
        print(f"[summary] {mode}: images={len(entries)} masks mean={np.mean(nums):.2f} "
              f"median={np.median(nums):.1f} min={min(nums)} max={max(nums)}")


if __name__ == "__main__":
    main()
