"""Prompt templates for the 5 progressive ablation modes on ERQA."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = (
    "You are an embodied AI spatial reasoning assistant. "
    "Analyze the provided visual observation(s) carefully and answer the multiple-choice question. "
    "Always end your response with `Final Answer: X` where X is a single option letter (one of the options provided)."
)


def format_grounding_evidence(grounding_entry: Optional[Dict[str, Any]]) -> str:
    """Format normalized GroundingDINO detections into concise spatial evidence text."""
    if not grounding_entry:
        return "No external object detections available."
    lines: List[str] = []
    for img_info in grounding_entry.get("images", []):
        img_idx = img_info.get("img_idx", 0)
        dets = img_info.get("detections", [])
        if not dets:
            continue
        det_strs = []
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy_norm"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            det_strs.append(
                f"{d['label']} (conf={d['score']:.2f}, box=[{x1:.2f},{y1:.2f},{x2:.2f},{y2:.2f}], "
                f"center=[{cx:.2f},{cy:.2f}])"
            )
        lines.append(f"Image {img_idx + 1}: " + "; ".join(det_strs))
    return "\n".join(lines) if lines else "No high-confidence object detections found."


def format_seg_evidence(seg_entry: Optional[Dict[str, Any]]) -> str:
    """Format segmentation mask summary into concise text."""
    if not seg_entry:
        return ""
    lines = [
        f"Image {info.get('img_idx', 0) + 1}: {info.get('mask_summary', '')}"
        for info in seg_entry.get("images", [])
        if info.get("mask_summary")
    ]
    return "\n".join(lines)


def build_user_prompt(
    question: str,
    mode: str,
    grounding_entry: Optional[Dict[str, Any]] = None,
    seg_entry: Optional[Dict[str, Any]] = None,
) -> str:
    """Build mode-specific user prompt adhering to our 5-stage ablation protocol."""
    if mode == "raw":
        return (
            f"Question:\n{question}\n\n"
            "Think briefly about the spatial layout and conclude with `Final Answer: <Letter>`."
        )

    if mode == "som_full":
        seg_txt = format_seg_evidence(seg_entry)
        return (
            "The image(s) have been overlaid with numbered semantic segmentation masks (Set-of-Mark).\n"
            f"{seg_txt}\n\n"
            f"Question:\n{question}\n\n"
            "Use the numbered region boundaries to reason about object locations and relations. "
            "Conclude with `Final Answer: <Letter>`."
        )

    if mode == "grounding":
        g_txt = format_grounding_evidence(grounding_entry)
        return (
            "Key target regions have been localized with bounding boxes (normalized [x1, y1, x2, y2] in [0, 1], "
            "where x increases left-to-right and y increases top-to-bottom):\n"
            f"{g_txt}\n\n"
            f"Question:\n{question}\n\n"
            "Use both the visual bounding boxes and coordinate cues to answer accurately. "
            "Conclude with `Final Answer: <Letter>`."
        )

    if mode == "local_som":
        g_txt = format_grounding_evidence(grounding_entry)
        seg_txt = format_seg_evidence(seg_entry)
        return (
            "To avoid full-image visual clutter, semantic segmentation masks have been overlaid ONLY inside "
            "the grounded target regions of interest (ROI).\n"
            f"Localized Coordinates:\n{g_txt}\n"
            f"Local Mask Summary:\n{seg_txt}\n\n"
            f"Question:\n{question}\n\n"
            "Reason using the unobstructed background context together with the highlighted local target boundaries. "
            "Conclude with `Final Answer: <Letter>`."
        )

    if mode == "self_check":
        g_txt = format_grounding_evidence(grounding_entry)
        seg_txt = format_seg_evidence(seg_entry)
        return (
            "You are given image(s) with localized target masks (ROI-restricted SoM) and structured coordinate evidence.\n"
            f"Localized Coordinates (normalized [0, 1]):\n{g_txt}\n"
            f"Local Mask Summary:\n{seg_txt}\n\n"
            f"Question:\n{question}\n\n"
            "Silently select a tentative option. Identify the target, reference object and viewpoint in the question. "
            "Check the decisive relation in the corresponding view. Image x increases rightward and y downward. "
            "A box center alone cannot establish depth or world-frame direction. Mask numbers identify regions only. "
            "Compare the strongest competing option against visible boundaries and scene context. "
            "If a detection conflicts with visible evidence, rely on the image. Missing detections do not prove absence. "
            "Revise only when the evidence supports it. Output only Final Answer: <Letter>."
        )

    raise ValueError(f"Unsupported ablation mode: {mode}")
