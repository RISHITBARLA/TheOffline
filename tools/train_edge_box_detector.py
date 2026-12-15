"""Offline PyTorch MobileNetV2-FPN anchor-free box detector trainer + ONNX exporter.

Designed to train cleanly on CPU/GPU without requiring PyPI `ultralytics` or `onnx` packages
and export a lightweight `320x320` ONNX model (`models/box_detector/box_detector.onnx`)
with exact `(1, 5, N)` YOLO-compatible output (`[cx, cy, w, h, conf]`) directly consumable by
``vision/box_detection.py`` (`YoloNcnnBoxDetector` via OpenCV DNN on Raspberry Pi 4 or Windows).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision.box_detection import decode_yolo_detections  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def letterbox_image_and_boxes(
    bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    input_size: int = 320,
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Match ``YoloNcnnBoxDetector`` preprocessing exactly (114-gray centered letterbox)."""
    h, w = bgr.shape[:2]
    scale = min(float(input_size) / float(w), float(input_size) / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    pad_x = (input_size - nw) // 2
    pad_y = (input_size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    out_boxes = boxes_xyxy.copy().astype(np.float32)
    if len(out_boxes) > 0:
        out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]] * scale + pad_x, 0.0, float(input_size))
        out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]] * scale + pad_y, 0.0, float(input_size))
        valid = (out_boxes[:, 2] - out_boxes[:, 0] >= 4.0) & (out_boxes[:, 3] - out_boxes[:, 1] >= 4.0)
        out_boxes = out_boxes[valid]
    return canvas, out_boxes, scale, pad_x, pad_y


class EdgeBoxDataset(Dataset):
    """Single-class (`0: box`) YOLO dataset with strong aerial + color + distractor augmentations."""

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        input_size: int = 320,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.images = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        self.labels_dir = labels_dir
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.images)

    def _load_sample(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        img_path = self.images[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            bgr = np.full((480, 640, 3), 114, dtype=np.uint8)
        h, w = bgr.shape[:2]

        lbl_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes: list[list[float]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, cx, cy, bw, bh = map(float, parts)
                x1 = max(0.0, (cx - 0.5 * bw) * w)
                y1 = max(0.0, (cy - 0.5 * bh) * h)
                x2 = min(float(w), (cx + 0.5 * bw) * w)
                y2 = min(float(h), (cy + 0.5 * bh) * h)
                if (x2 - x1) >= 4.0 and (y2 - y1) >= 4.0:
                    boxes.append([x1, y1, x2, y2])
        arr_boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        return bgr, arr_boxes

    def _apply_augment(self, bgr: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = bgr.shape[:2]

        # Random horizontal flip
        if self.rng.random() < 0.5:
            bgr = cv2.flip(bgr, 1)
            if len(boxes) > 0:
                old_x1 = boxes[:, 0].copy()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - old_x1

        # Random vertical flip (valid for nadir downward drone views)
        if self.rng.random() < 0.5:
            bgr = cv2.flip(bgr, 0)
            if len(boxes) > 0:
                old_y1 = boxes[:, 1].copy()
                boxes[:, 1] = h - boxes[:, 3]
                boxes[:, 3] = h - old_y1

        # Random 90-degree rotation (90/180/270 deg) for yaw invariance
        if self.rng.random() < 0.5:
            k = self.rng.choice([1, 2, 3])
            bgr = np.ascontiguousarray(np.rot90(bgr, k))
            if len(boxes) > 0:
                new_boxes = np.empty_like(boxes)
                if k == 1:  # 90 CCW: (x, y) -> (y, w - x)
                    new_boxes[:, 0] = boxes[:, 1]
                    new_boxes[:, 1] = w - boxes[:, 2]
                    new_boxes[:, 2] = boxes[:, 3]
                    new_boxes[:, 3] = w - boxes[:, 0]
                elif k == 2:  # 180
                    new_boxes[:, 0] = w - boxes[:, 2]
                    new_boxes[:, 1] = h - boxes[:, 3]
                    new_boxes[:, 2] = w - boxes[:, 0]
                    new_boxes[:, 3] = h - boxes[:, 1]
                else:  # 270 CCW / 90 CW: (x, y) -> (h - y, x)
                    new_boxes[:, 0] = h - boxes[:, 3]
                    new_boxes[:, 1] = boxes[:, 0]
                    new_boxes[:, 2] = h - boxes[:, 1]
                    new_boxes[:, 3] = boxes[:, 2]
                boxes = new_boxes
            h, w = bgr.shape[:2]

        # Random scale / crop jitter simulating 2-12m altitude changes
        if self.rng.random() < 0.65:
            scale = self.rng.uniform(0.55, 1.25)
            nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
            scaled = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((h, w, 3), self.rng.randint(85, 145), dtype=np.uint8)
            dx = self.rng.randint(-max(1, abs(nw - w) // 2 + 20), max(1, abs(nw - w) // 2 + 20))
            dy = self.rng.randint(-max(1, abs(nh - h) // 2 + 20), max(1, abs(nh - h) // 2 + 20))
            ox = (w - nw) // 2 + dx
            oy = (h - nh) // 2 + dy
            sx0, sy0 = max(0, -ox), max(0, -oy)
            dx0, dy0 = max(0, ox), max(0, oy)
            cw = min(nw - sx0, w - dx0)
            ch = min(nh - sy0, h - dy0)
            if cw > 32 and ch > 32:
                canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = scaled[sy0 : sy0 + ch, sx0 : sx0 + cw]
                bgr = canvas
                if len(boxes) > 0:
                    boxes = boxes * scale
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] + ox, 0.0, float(w))
                    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] + oy, 0.0, float(h))
                    valid = (boxes[:, 2] - boxes[:, 0] >= 10.0) & (boxes[:, 3] - boxes[:, 1] >= 10.0)
                    boxes = boxes[valid]

        # Strong HSV shift so plain box colors (brown/white/black/blue/red) all generalize
        if self.rng.random() < 0.70:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int32)
            hsv[..., 0] = (hsv[..., 0] + self.rng.randint(-45, 45)) % 180
            hsv[..., 1] = np.clip((hsv[..., 1] * self.rng.uniform(0.45, 1.55)).astype(np.int32), 0, 255)
            hsv[..., 2] = np.clip((hsv[..., 2] * self.rng.uniform(0.65, 1.35)).astype(np.int32), 0, 255)
            bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Synthetic tape / shipping label distractors pasted inside box face (forces model to ignore labels)
        if len(boxes) > 0 and self.rng.random() < 0.40:
            for b in boxes:
                x1, y1, x2, y2 = map(int, b)
                bw, bh = x2 - x1, y2 - y1
                if bw >= 30 and bh >= 30:
                    lw = self.rng.randint(max(6, bw // 7), max(10, bw // 3))
                    lh = self.rng.randint(max(5, bh // 7), max(9, bh // 3))
                    lx = self.rng.randint(x1 + 2, max(x1 + 2, x2 - lw - 2))
                    ly = self.rng.randint(y1 + 2, max(y1 + 2, y2 - lh - 2))
                    shade = self.rng.randint(215, 250) if self.rng.random() < 0.7 else self.rng.randint(20, 60)
                    cv2.rectangle(bgr, (lx, ly), (lx + lw, ly + lh), (shade, shade, shade), -1)

        # Drone motion blur / sensor noise
        if self.rng.random() < 0.22:
            k = self.rng.choice([3, 5])
            bgr = cv2.GaussianBlur(bgr, (k, k), 0)

        return bgr, boxes

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        bgr, boxes = self._load_sample(idx)
        if self.augment:
            bgr, boxes = self._apply_augment(bgr, boxes)
        canvas, lb_boxes, _, _, _ = letterbox_image_and_boxes(bgr, boxes, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor_img = torch.from_numpy(rgb.transpose(2, 0, 1))
        tensor_boxes = torch.from_numpy(lb_boxes)
        return tensor_img, tensor_boxes


def collate_edge_batch(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    return imgs, boxes


class DWSepConv(nn.Module):
    """ARM-NEON friendly depthwise-separable Conv3x3 + BN + ReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        return self.act(self.bn2(self.pw(x)))


class EdgeBoxNet(nn.Module):
    """MobileNetV2 + lightweight FPN + single-class anchor-free head exporting `(B, 5, N)`."""

    STRIDES = (8, 16, 32)

    def __init__(self, input_size: int = 320, fpn_ch: int = 64, pretrained: bool = True, freeze_stage3: bool = True) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.freeze_stage3 = bool(freeze_stage3)
        weights = torchvision.models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        feats = torchvision.models.mobilenet_v2(weights=weights).features
        self.stage3 = nn.Sequential(*list(feats[:7]))     # stride 8, 32 ch
        self.stage4 = nn.Sequential(*list(feats[7:14]))   # stride 16, 96 ch
        self.stage5 = nn.Sequential(*list(feats[14:18]))  # stride 32, 320 ch

        if self.freeze_stage3:
            for p in self.stage3.parameters():
                p.requires_grad = False

        self.lat5 = nn.Sequential(nn.Conv2d(320, fpn_ch, 1, bias=False), nn.BatchNorm2d(fpn_ch), nn.ReLU(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(96, fpn_ch, 1, bias=False), nn.BatchNorm2d(fpn_ch), nn.ReLU(inplace=True))
        self.lat3 = nn.Sequential(nn.Conv2d(32, fpn_ch, 1, bias=False), nn.BatchNorm2d(fpn_ch), nn.ReLU(inplace=True))

        self.smooth4 = DWSepConv(fpn_ch, fpn_ch)
        self.smooth3 = DWSepConv(fpn_ch, fpn_ch)

        self.cls_tower = DWSepConv(fpn_ch, fpn_ch)
        self.reg_tower = DWSepConv(fpn_ch, fpn_ch)

        self.cls_out = nn.Conv2d(fpn_ch, 1, 1)
        self.reg_out = nn.Conv2d(fpn_ch, 4, 1)

        # Focal-loss prior bias (~0.01) & positive initial box extents (2*stride)
        nn.init.constant_(self.cls_out.bias, -4.595)
        nn.init.constant_(self.reg_out.bias, 1.5)

        # Built-in ImageNet normalization so OpenCV DNN feeds standard [0, 1] RGB
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("inv_std", torch.tensor([1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        # Constant pixel center grids per FPN level (for ONNX-native decoding)
        for idx, stride in enumerate(self.STRIDES):
            g = self.input_size // stride
            gy, gx = torch.meshgrid(
                (torch.arange(g, dtype=torch.float32) + 0.5) * float(stride),
                (torch.arange(g, dtype=torch.float32) + 0.5) * float(stride),
                indexing="ij",
            )
            self.register_buffer(f"gx_{idx}", gx.view(1, 1, g, g))
            self.register_buffer(f"gy_{idx}", gy.view(1, 1, g, g))

    def forward_raw(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
        x_norm = (x - self.mean) * self.inv_std
        if self.training and self.freeze_stage3:
            self.stage3.eval()
            with torch.no_grad():
                c3 = self.stage3(x_norm)
        else:
            c3 = self.stage3(x_norm)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)

        p5 = self.lat5(c5)
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, scale_factor=2.0, mode="nearest"))

        outputs: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for feat, stride in ((p3, 8), (p4, 16), (p5, 32)):
            cls_logit = self.cls_out(self.cls_tower(feat))
            reg_ltrb = F.relu(self.reg_out(self.reg_tower(feat))) * float(stride)
            outputs.append((cls_logit, reg_ltrb, stride))
        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(B, 5, N)` YOLO-compatible tensor `[cx, cy, w, h, conf]` in input pixels."""
        raw = self.forward_raw(x)
        bsz = x.shape[0]
        decoded_levels: list[torch.Tensor] = []
        for idx, (cls_logit, reg_ltrb, _) in enumerate(raw):
            gx = getattr(self, f"gx_{idx}")
            gy = getattr(self, f"gy_{idx}")
            l = reg_ltrb[:, 0:1, :, :]
            t = reg_ltrb[:, 1:2, :, :]
            r = reg_ltrb[:, 2:3, :, :]
            b = reg_ltrb[:, 3:4, :, :]
            cx = gx + 0.5 * (r - l)
            cy = gy + 0.5 * (b - t)
            bw = l + r
            bh = t + b
            conf = torch.sigmoid(cls_logit)
            lvl = torch.cat([cx, cy, bw, bh, conf], dim=1).reshape(bsz, 5, -1)
            decoded_levels.append(lvl)
        return torch.cat(decoded_levels, dim=2)


def compute_giou_loss(pred_xyxy: torch.Tensor, tgt_xyxy: torch.Tensor) -> torch.Tensor:
    ix1 = torch.maximum(pred_xyxy[:, 0], tgt_xyxy[:, 0])
    iy1 = torch.maximum(pred_xyxy[:, 1], tgt_xyxy[:, 1])
    ix2 = torch.minimum(pred_xyxy[:, 2], tgt_xyxy[:, 2])
    iy2 = torch.minimum(pred_xyxy[:, 3], tgt_xyxy[:, 3])
    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)

    area_p = torch.clamp(pred_xyxy[:, 2] - pred_xyxy[:, 0], min=0.0) * torch.clamp(pred_xyxy[:, 3] - pred_xyxy[:, 1], min=0.0)
    area_t = torch.clamp(tgt_xyxy[:, 2] - tgt_xyxy[:, 0], min=0.0) * torch.clamp(tgt_xyxy[:, 3] - tgt_xyxy[:, 1], min=0.0)
    union = area_p + area_t - inter + 1e-6
    iou = inter / union

    ex1 = torch.minimum(pred_xyxy[:, 0], tgt_xyxy[:, 0])
    ey1 = torch.minimum(pred_xyxy[:, 1], tgt_xyxy[:, 1])
    ex2 = torch.maximum(pred_xyxy[:, 2], tgt_xyxy[:, 2])
    ey2 = torch.maximum(pred_xyxy[:, 3], tgt_xyxy[:, 3])
    enc_area = torch.clamp(ex2 - ex1, min=0.0) * torch.clamp(ey2 - ey1, min=0.0) + 1e-6
    giou = iou - (enc_area - union) / enc_area
    return (1.0 - giou).mean()


def compute_edge_box_loss(
    raw_outputs: list[tuple[torch.Tensor, torch.Tensor, int]],
    gt_boxes_batch: list[torch.Tensor],
    input_size: int = 320,
) -> tuple[torch.Tensor, float, float]:
    """Anchor-free FCOS-style focal + GIoU loss across P3/P4/P5 with centerness weighting."""
    device = raw_outputs[0][0].device
    scale_ranges = ((0.0, 92.0), (54.0, 185.0), (115.0, float(input_size * 2)))

    cls_losses: list[torch.Tensor] = []
    reg_losses: list[torch.Tensor] = []
    total_pos = 0

    for lvl_idx, (cls_logit, reg_ltrb, stride) in enumerate(raw_outputs):
        bsz, _, gh, gw = cls_logit.shape
        lo, hi = scale_ranges[lvl_idx]
        gy, gx = torch.meshgrid(
            (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * float(stride),
            (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * float(stride),
            indexing="ij",
        )
        cls_target = torch.zeros((bsz, 1, gh, gw), device=device, dtype=torch.float32)
        pos_mask = torch.zeros((bsz, gh, gw), device=device, dtype=torch.bool)
        tgt_xyxy_grid = torch.zeros((bsz, 4, gh, gw), device=device, dtype=torch.float32)

        for b_idx, boxes in enumerate(gt_boxes_batch):
            if len(boxes) == 0:
                continue
            boxes_d = boxes.to(device)
            best_area = torch.full((gh, gw), 1e12, device=device, dtype=torch.float32)
            for box in boxes_d:
                x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
                bw, bh = x2 - x1, y2 - y1
                max_side = float(max(bw.item(), bh.item()))
                if not (lo <= max_side <= hi):
                    continue
                area = bw * bh
                # Central 60% sub-box ensures crisp, well-centered positives
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                rx, ry = max(float(stride) * 0.75, 0.30 * bw.item()), max(float(stride) * 0.75, 0.30 * bh.item())
                inside = (
                    (gx >= max(x1.item(), cx.item() - rx))
                    & (gx <= min(x2.item(), cx.item() + rx))
                    & (gy >= max(y1.item(), cy.item() - ry))
                    & (gy <= min(y2.item(), cy.item() + ry))
                )
                if not bool(inside.any()):
                    # Fallback to single nearest cell to box center
                    ci = max(0, min(gw - 1, int(cx.item() // stride)))
                    ri = max(0, min(gh - 1, int(cy.item() // stride)))
                    inside[ri, ci] = True

                choose = inside & (area < best_area)
                if bool(choose.any()):
                    best_area[choose] = area
                    pos_mask[b_idx] |= choose
                    # Soft quality label peaking at 1.0 near center
                    l_t = torch.clamp(gx[choose] - x1, min=1e-3)
                    r_t = torch.clamp(x2 - gx[choose], min=1e-3)
                    t_t = torch.clamp(gy[choose] - y1, min=1e-3)
                    b_t = torch.clamp(y2 - gy[choose], min=1e-3)
                    cent = torch.sqrt(
                        (torch.minimum(l_t, r_t) / torch.maximum(l_t, r_t))
                        * (torch.minimum(t_t, b_t) / torch.maximum(t_t, b_t))
                    )
                    cls_target[b_idx, 0][choose] = 0.5 + 0.5 * cent
                    tgt_xyxy_grid[b_idx, 0][choose] = x1
                    tgt_xyxy_grid[b_idx, 1][choose] = y1
                    tgt_xyxy_grid[b_idx, 2][choose] = x2
                    tgt_xyxy_grid[b_idx, 3][choose] = y2

        # Sigmoid focal loss across all positives & hard negatives
        p = torch.sigmoid(cls_logit)
        bce = F.binary_cross_entropy_with_logits(cls_logit, cls_target, reduction="none")
        is_pos = (cls_target > 0.0).float()
        alpha_t = 0.30 * is_pos + 0.70 * (1.0 - is_pos)
        mod = torch.abs(cls_target - p) ** 2.0
        cls_losses.append((alpha_t * mod * bce).sum())

        n_pos = int(pos_mask.sum().item())
        total_pos += n_pos
        if n_pos > 0:
            gx_b = gx.unsqueeze(0).expand(bsz, -1, -1)[pos_mask]
            gy_b = gy.unsqueeze(0).expand(bsz, -1, -1)[pos_mask]
            l_p = reg_ltrb[:, 0][pos_mask]
            t_p = reg_ltrb[:, 1][pos_mask]
            r_p = reg_ltrb[:, 2][pos_mask]
            b_p = reg_ltrb[:, 3][pos_mask]
            pred_xyxy = torch.stack([gx_b - l_p, gy_b - t_p, gx_b + r_p, gy_b + b_p], dim=1)
            tgt_xyxy = torch.stack(
                [
                    tgt_xyxy_grid[:, 0][pos_mask],
                    tgt_xyxy_grid[:, 1][pos_mask],
                    tgt_xyxy_grid[:, 2][pos_mask],
                    tgt_xyxy_grid[:, 3][pos_mask],
                ],
                dim=1,
            )
            giou_l = compute_giou_loss(pred_xyxy, tgt_xyxy)
            reg_losses.append(giou_l * float(n_pos))

    norm = float(max(1, total_pos))
    loss_cls = sum(cls_losses) / norm
    loss_reg = (sum(reg_losses) / norm) if reg_losses else torch.tensor(0.0, device=device)
    total = loss_cls + 2.5 * loss_reg
    return total, float(loss_cls.item()), float(loss_reg.item())


def _box_iou_xywh_xyxy(xywh: tuple[int, int, int, int], xyxy: tuple[float, float, float, float]) -> float:
    x1, y1, w, h = xywh
    x2, y2 = x1 + w, y1 + h
    gx1, gy1, gx2, gy2 = xyxy
    ix1, iy1 = max(x1, gx1), max(y1, gy1)
    ix2, iy2 = min(x2, gx2), min(y2, gy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = float(w * h) + max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1) - inter
    return inter / max(1e-6, union)


@torch.no_grad()
def evaluate_split(
    model: EdgeBoxNet,
    images_dir: Path,
    labels_dir: Path,
    input_size: int = 320,
    conf_thresholds: tuple[float, ...] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60),
    iou_match: float = 0.50,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate precision, recall, F1, and negative-image FP rate across confidence thresholds."""
    model.eval()
    dev = device if device is not None else next(model.parameters()).device
    img_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raw_cache: list[tuple[np.ndarray, int, int, float, int, int, list[tuple[float, float, float, float]]]] = []

    for img_path in img_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        fh, fw = bgr.shape[:2]
        gt: list[tuple[float, float, float, float]] = []
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    gt.append(((cx - 0.5 * bw) * fw, (cy - 0.5 * bh) * fh, (cx + 0.5 * bw) * fw, (cy + 0.5 * bh) * fh))
        canvas, _, scale, pad_x, pad_y = letterbox_image_and_boxes(bgr, np.zeros((0, 4), dtype=np.float32), input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(dev)
        out = model(inp).cpu().numpy()
        raw_cache.append((out, fw, fh, scale, pad_x, pad_y, gt))

    sweep: list[dict[str, Any]] = []
    for conf in conf_thresholds:
        tp = fp = fn = neg_imgs = neg_fp_imgs = 0
        for out, fw, fh, scale, pad_x, pad_y, gt in raw_cache:
            cands = decode_yolo_detections(
                out,
                frame_w=fw,
                frame_h=fh,
                input_size=input_size,
                scale_ratio=scale,
                pad_x=float(pad_x),
                pad_y=float(pad_y),
                conf_thresh=conf,
                iou_thresh=0.45,
                box_class_ids=(0,),
                a3_class_ids=(),
                allow_standalone_a3=False,
            )
            if not gt:
                neg_imgs += 1
                if cands:
                    neg_fp_imgs += 1
                    fp += len(cands)
                continue

            matched: set[int] = set()
            for cand in cands:
                best_j = -1
                best_iou = 0.0
                for j, gbox in enumerate(gt):
                    if j in matched:
                        continue
                    iou = _box_iou_xywh_xyxy(cand.bbox, gbox)
                    if iou >= iou_match and iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0:
                    matched.add(best_j)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt) - len(matched)

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-6, prec + rec)
        sweep.append(
            {
                "conf": conf,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "neg_imgs": neg_imgs,
                "neg_fp_imgs": neg_fp_imgs,
                "neg_fp_rate": round(neg_fp_imgs / max(1, neg_imgs), 4),
            }
        )

    # Prefer highest precision among configs with recall >= 0.90, else best F1
    high_rec = [s for s in sweep if s["recall"] >= 0.90]
    best = max(high_rec, key=lambda s: (s["precision"], s["f1"])) if high_rec else max(sweep, key=lambda s: s["f1"])
    return {"best": best, "sweep": sweep}


def export_edge_box_onnx(
    model: EdgeBoxNet,
    out_dir: Path,
    conf_threshold: float,
    iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Export trained ``EdgeBoxNet`` to ``models/box_detector/box_detector.onnx`` + ``model_meta.json``."""
    import torch.onnx._internal.onnx_proto_utils as opu

    orig_fn = opu._add_onnxscript_fn
    opu._add_onnxscript_fn = lambda proto, *a, **kw: proto
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale model weights so YoloNcnnBoxDetector cleanly loads this exact export
    for pattern in ("*.param", "*.bin", "*.onnx"):
        for old in out_dir.glob(pattern):
            old.unlink()

    onnx_path = out_dir / "box_detector.onnx"
    orig_dev = next(model.parameters()).device
    model.to("cpu").eval()
    dummy = torch.randn(1, 3, model.input_size, model.input_size, dtype=torch.float32)
    try:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            opset_version=12,
            input_names=["images"],
            output_names=["output0"],
            dynamo=False,
        )
    finally:
        opu._add_onnxscript_fn = orig_fn

    # Verify numerical parity through OpenCV DNN right after export
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    net.setInput(dummy.numpy())
    cv_out = net.forward()
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    model.to(orig_dev)
    max_diff = float(np.max(np.abs(cv_out - pt_out)))

    meta = {
        "model_family": "edge_mobilenetv2_fpn_anchor_free",
        "input_size": int(model.input_size),
        "conf_threshold": round(float(conf_threshold), 3),
        "iou_threshold": float(iou_threshold),
        "box_class_ids": [0],
        "a3_class_ids": [],
        "allow_standalone_a3": False,
        "ncnn_threads": 2,
        "input_blob": "images",
        "output_blob": "output0",
        "min_box_side_px": 14,
        "max_box_side_px": None,
    }
    meta_path = out_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "onnx_shape": list(cv_out.shape),
        "cv2_dnn_max_diff": round(max_diff, 6),
        "meta_path": str(meta_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MobileNetV2-FPN single-class box detector and export ONNX.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset_yolo_v1")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "models" / "box_detector")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "runs" / "edge_box_v1" / "best.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--fpn-ch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, int(args.threads)))

    train_ds = EdgeBoxDataset(args.dataset / "images" / "train", args.dataset / "labels" / "train", args.imgsz, augment=True, seed=args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_edge_batch, num_workers=0, pin_memory=(device.type == "cuda"))

    model = EdgeBoxNet(input_size=args.imgsz, fpn_ch=args.fpn_ch, pretrained=True, freeze_stage3=(device.type == "cpu")).to(device)
    backbone_params = [p for p in list(model.stage3.parameters()) + list(model.stage4.parameters()) + list(model.stage5.parameters()) if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("stage3.", "stage4.", "stage5."))]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr * 0.35}, {"params": head_params, "lr": args.lr}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.lr * 0.35, args.lr],
        epochs=max(1, args.epochs),
        steps_per_epoch=max(1, len(loader)),
        pct_start=0.2,
    )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_conf = 0.45
    t_all = time.perf_counter()

    print(
        f"Training EdgeBoxNet (device={device}, imgsz={args.imgsz}, fpn_ch={args.fpn_ch}, train_imgs={len(train_ds)}, "
        f"epochs={args.epochs}, batch={args.batch})",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tot_l = tot_c = tot_r = 0.0
        steps = 0
        for imgs, boxes in loader:
            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            raw = model.forward_raw(imgs)
            loss, lc, lr_val = compute_edge_box_loss(raw, boxes, input_size=args.imgsz)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
            optimizer.step()
            scheduler.step()
            tot_l += float(loss.item())
            tot_c += lc
            tot_r += lr_val
            steps += 1

        dt = time.perf_counter() - t0
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            val_res = evaluate_split(model, args.dataset / "images" / "val", args.dataset / "labels" / "val", args.imgsz, device=device)
            b = val_res["best"]
            score = b["f1"] - 0.35 * b["neg_fp_rate"]
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | loss={tot_l/max(1,steps):.3f} "
                f"(cls={tot_c/max(1,steps):.3f}, reg={tot_r/max(1,steps):.3f}) | "
                f"val P={b['precision']:.3f} R={b['recall']:.3f} F1={b['f1']:.3f} negFP={b['neg_fp_rate']:.3f} @conf={b['conf']}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_conf = float(b["conf"])
                torch.save({"state_dict": model.state_dict(), "input_size": args.imgsz, "fpn_ch": args.fpn_ch, "best_val": b}, args.checkpoint)
                export_edge_box_onnx(model, args.out_dir, conf_threshold=best_conf)
        else:
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | loss={tot_l/max(1,steps):.3f} "
                f"(cls={tot_c/max(1,steps):.3f}, reg={tot_r/max(1,steps):.3f})",
                flush=True,
            )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    val_final = evaluate_split(model, args.dataset / "images" / "val", args.dataset / "labels" / "val", args.imgsz, device=device)
    test_final = evaluate_split(model, args.dataset / "images" / "test", args.dataset / "labels" / "test", args.imgsz, device=device)
    export_info = export_edge_box_onnx(model, args.out_dir, conf_threshold=best_conf)

    report = {
        "train_seconds": round(time.perf_counter() - t_all, 1),
        "best_conf_threshold": best_conf,
        "val_summary": val_final["best"],
        "val_sweep": val_final["sweep"],
        "test_summary": test_final["best"],
        "export": export_info,
    }
    report_path = args.checkpoint.parent / "train_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== TRAINING & EXPORT COMPLETE ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
