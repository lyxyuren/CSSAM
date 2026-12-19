import os
from typing import Optional, List

import cv2
import numpy as np
from PIL import Image


def _wrap_text(text: str, max_chars: int = 56) -> List[str]:
    text = str(text).replace("\n", " ").strip()
    if not text:
        return [""]

    lines = []
    current = ""

    for token in text.split(" "):
        if not current:
            current = token
        elif len(current) + len(token) + 1 <= max_chars:
            current = current + " " + token
        else:
            lines.append(current)
            current = token

    if current:
        lines.append(current)

    return lines


def _wrap_long_string(text: str, max_chars: int = 76) -> List[str]:
    """
    Wrap long strings such as file paths without truncation.
    It first tries to break at '/', then falls back to fixed-width chunks.
    """
    text = str(text).replace("\n", " ").strip()
    if not text:
        return [""]

    lines: List[str] = []
    current = ""

    # Preserve path separators while allowing line breaks around them.
    parts = text.split("/")
    for i, part in enumerate(parts):
        token = part if i == 0 else "/" + part

        if not current:
            current = token
        elif len(current) + len(token) <= max_chars:
            current += token
        else:
            if current:
                lines.append(current)

            # If a single token is still too long, split it.
            while len(token) > max_chars:
                lines.append(token[:max_chars])
                token = token[max_chars:]

            current = token

    if current:
        lines.append(current)

    return lines


def _draw_lines(
    canvas: np.ndarray,
    lines: List[str],
    x: int,
    y: int,
    font_scale: float = 0.45,
    color: tuple = (40, 40, 40),
    thickness: int = 1,
    line_gap: int = 22,
    max_y: Optional[int] = None,
) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX

    for line in lines:
        if max_y is not None and y > max_y:
            cv2.putText(
                canvas,
                "...",
                (x, y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
            y += line_gap
            break

        cv2.putText(
            canvas,
            line,
            (x, y),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += line_gap

    return y


def _draw_key_value(
    canvas: np.ndarray,
    key: str,
    value: str,
    x: int,
    y: int,
    max_chars: int = 76,
    font_scale: float = 0.45,
    line_gap: int = 22,
    max_y: Optional[int] = None,
    wrap_as_path: bool = False,
) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX

    if max_y is not None and y > max_y:
        return y

    cv2.putText(
        canvas,
        f"{key}:",
        (x, y),
        font,
        font_scale,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    y += line_gap

    if wrap_as_path:
        lines = _wrap_long_string(str(value), max_chars=max_chars)
    else:
        lines = _wrap_text(str(value), max_chars=max_chars)

    y = _draw_lines(
        canvas=canvas,
        lines=lines,
        x=x + 12,
        y=y,
        font_scale=font_scale,
        color=(45, 45, 45),
        thickness=1,
        line_gap=line_gap,
        max_y=max_y,
    )

    return y + 6


def save_overlay(
    image_path: str,
    pred_map: np.ndarray,
    out_path: str,
    gt_map: Optional[np.ndarray] = None,
    pred_threshold: float = 0.5,
    text: str = "",
    iou: Optional[float] = None,
    gt_ratio: Optional[float] = None,
    sample_index: Optional[int] = None,
    mask_path: str = "",
) -> None:
    """
    Save visualization result.

    Output layout:
        original image | predicted binary heatmap | prediction overlay | GT mask | information panel

    The right-side information panel includes:
        - text prompt
        - sample index
        - prediction-GT IoU
        - GT mask area ratio
        - prediction threshold
        - full image path, wrapped across multiple lines
        - full mask path, wrapped across multiple lines
    """
    img = np.array(Image.open(image_path).convert("RGB"))

    if pred_map.ndim != 2:
        pred_map = np.squeeze(pred_map)
    pred_map = pred_map.astype(np.float32)

    if img.shape[:2] != pred_map.shape:
        img = cv2.resize(
            img,
            (pred_map.shape[1], pred_map.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    image_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    pred_bin = (pred_map >= pred_threshold).astype(np.uint8) * 255
    heatmap = cv2.applyColorMap(pred_bin, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 0.7, heatmap, 0.3, 0)

    panels = [image_bgr, heatmap, overlay]

    if gt_map is not None:
        if gt_map.ndim != 2:
            gt_map = np.squeeze(gt_map)

        if gt_map.shape != pred_map.shape:
            gt_map = cv2.resize(
                gt_map,
                (pred_map.shape[1], pred_map.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        gt_u8 = (gt_map > 0).astype(np.uint8) * 255
        gt_bgr = cv2.cvtColor(gt_u8, cv2.COLOR_GRAY2BGR)
        panels.append(gt_bgr)

    visual_panel = np.concatenate(panels, axis=1)

    h = visual_panel.shape[0]
    info_w = 760
    info_panel = np.ones((h, info_w, 3), dtype=np.uint8) * 255

    x = 20
    y = 34
    line_gap = 22
    max_y = h - 24
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        info_panel,
        "Sample Information",
        (x, y),
        font,
        0.72,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    y += line_gap * 2

    if sample_index is not None:
        y = _draw_key_value(
            canvas=info_panel,
            key="Sample index",
            value=str(sample_index),
            x=x,
            y=y,
            max_chars=82,
            font_scale=0.45,
            line_gap=line_gap,
            max_y=max_y,
        )

    y = _draw_key_value(
        canvas=info_panel,
        key="Text",
        value=text,
        x=x,
        y=y,
        max_chars=86,
        font_scale=0.45,
        line_gap=line_gap,
        max_y=max_y,
    )

    iou_text = "N/A" if iou is None else f"{iou:.4f}"
    gt_ratio_text = "N/A" if gt_ratio is None else f"{gt_ratio:.4%}"

    y = _draw_key_value(
        canvas=info_panel,
        key="IoU",
        value=iou_text,
        x=x,
        y=y,
        max_chars=82,
        font_scale=0.45,
        line_gap=line_gap,
        max_y=max_y,
    )

    y = _draw_key_value(
        canvas=info_panel,
        key="GT mask ratio",
        value=gt_ratio_text,
        x=x,
        y=y,
        max_chars=82,
        font_scale=0.45,
        line_gap=line_gap,
        max_y=max_y,
    )

    y = _draw_key_value(
        canvas=info_panel,
        key="Pred threshold",
        value=f"{pred_threshold:.3f}",
        x=x,
        y=y,
        max_chars=82,
        font_scale=0.45,
        line_gap=line_gap,
        max_y=max_y,
    )

    y = _draw_key_value(
        canvas=info_panel,
        key="Image path",
        value=image_path,
        x=x,
        y=y,
        max_chars=92,
        font_scale=0.38,
        line_gap=19,
        max_y=max_y,
        wrap_as_path=True,
    )

    if mask_path:
        y = _draw_key_value(
            canvas=info_panel,
            key="Mask path",
            value=mask_path,
            x=x,
            y=y,
            max_chars=92,
            font_scale=0.38,
            line_gap=19,
            max_y=max_y,
            wrap_as_path=True,
        )

    final_img = np.concatenate([visual_panel, info_panel], axis=1)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(out_path, final_img)