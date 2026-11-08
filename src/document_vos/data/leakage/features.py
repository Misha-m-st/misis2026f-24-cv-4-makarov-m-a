"""Image IO and model inference boundaries; deterministic, versioned descriptors."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.fft import dctn

from document_vos.data import Frame, Sequence, load_binary
from document_vos.geometry import validate_quad
from document_vos.io import PipelineError, digest, sha256

PREPROCESS = {
    "version": 1,
    "rgb": "Pillow.convert(RGB), no EXIF transpose",
    "sscd": "Pillow bilinear resize 320x320; float32 /255; ImageNet mean/std; L2",
    "document": "ordered polygon perspective 320x320; masked bbox on black otherwise",
    "phash": "Pillow LANCZOS L 32x32, orthonormal DCT-II 8x8 median excluding DC",
    "min_document_side": 8,
    "min_visible_fraction": 0.8,
}


@dataclass(frozen=True)
class FrameFeature:
    index: int
    file_sha256: str
    pixel_sha256: str
    mask_sha256: str | None
    width: int
    height: int
    full: str
    document: str | None
    document_problem: str | None

    def to_dict(self):
        return asdict(self)


def sample_indices(seq: Sequence) -> list[int]:
    """One second from the previous selected timestamp, plus both endpoints."""
    if seq.frames[0].time_s is None:
        return sorted(set(np.linspace(0, len(seq.frames) - 1, min(64, len(seq.frames)), dtype=int)))
    selected, last = [0], seq.frames[0].time_s
    for i, frame in enumerate(seq.frames[1:], 1):
        if frame.time_s - last >= 1.0:
            selected.append(i)
            last = frame.time_s
    return sorted(set(selected + [len(seq.frames) - 1]))


def pixel_hash(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    h = hashlib.sha256(f"RGB:{rgb.width}x{rgb.height}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def phash(image: Image.Image) -> str:
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    values = dctn(gray, type=2, norm="ortho")[:8, :8].ravel()
    bits = values > np.median(values[1:])
    bits[0] = False
    return np.packbits(bits).tobytes().hex()


def document_view(image: Image.Image, frame: Frame) -> tuple[Image.Image | None, str | None]:
    """Reject clipped/degenerate regions rather than silently fabricating document pixels."""
    if frame.polygon is not None:
        p = validate_quad(frame.polygon).astype(np.float32)
        area = abs(cv2.contourArea(p))
        rectangle = np.array(
            [
                [0, 0],
                [image.width - 1, 0],
                [image.width - 1, image.height - 1],
                [0, image.height - 1],
            ],
            np.float32,
        )
        visible, _ = cv2.intersectConvexConvex(p, rectangle)
        sides = np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)
        if min(sides) < PREPROCESS["min_document_side"] or area <= 1:
            return None, "too_small"
        if visible / area < PREPROCESS["min_visible_fraction"]:
            return None, "clipped"
        dst = np.array([[0, 0], [319, 0], [319, 319], [0, 319]], np.float32)
        transform = cv2.getPerspectiveTransform(p, dst)
        view = cv2.warpPerspective(np.asarray(image), transform, (320, 320))
        return Image.fromarray(view), None
    if frame.mask:
        mask = load_binary(Path(frame.mask), image.size).astype(bool)
        ys, xs = np.where(mask)
        if not len(xs) or min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) < 8:
            return None, "empty_or_small_mask"
        array = np.asarray(image).copy()
        array[~mask] = 0
        return Image.fromarray(array[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]), None
    return None, "no_annotation"


def content_identity(seq: Sequence, hashes: list[tuple[str, str | None]]) -> str:
    return digest({"sequence": seq.to_dict(), "content": hashes})


def sequence_content(seq: Sequence) -> tuple[str, str]:
    hashes = [(sha256(Path(f.path)), sha256(Path(f.mask)) if f.mask else None) for f in seq.frames]
    return seq.key, content_identity(seq, hashes)


def extract_sequence(seq: Sequence) -> list[FrameFeature]:
    rows = []
    for i, frame in enumerate(seq.frames):
        before = sha256(Path(frame.path))
        mask = sha256(Path(frame.mask)) if frame.mask else None
        with Image.open(frame.path) as im:
            rgb = im.convert("RGB")
        view, problem = document_view(rgb, frame)
        rows.append(
            FrameFeature(
                i,
                before,
                pixel_hash(rgb),
                mask,
                rgb.width,
                rgb.height,
                phash(rgb),
                phash(view) if view is not None else None,
                problem,
            )
        )
    return rows


class SSCD:
    """Only a caller-supplied, SHA-256 pinned local TorchScript model is loaded."""

    def __init__(self, path: Path, expected: str, device: str):
        if sha256(path) != expected:
            raise PipelineError("SSCD: контрольная сумма весов не совпадает с протоколом")
        import torch

        self.torch, self.device = torch, device
        self.model = torch.jit.load(str(path), map_location=device).eval()

    def encode(self, images: list[Image.Image]) -> np.ndarray:
        arrays = [
            np.asarray(im.resize((320, 320), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            for im in images
        ]
        batch = np.stack(arrays).transpose(0, 3, 1, 2)
        batch = (
            batch - np.array([0.485, 0.456, 0.406], np.float32)[None, :, None, None]
        ) / np.array([0.229, 0.224, 0.225], np.float32)[None, :, None, None]
        with self.torch.inference_mode():
            values = self.model(self.torch.from_numpy(batch).to(self.device)).float()
            values = self.torch.nn.functional.normalize(values, dim=1)
        result = values.cpu().numpy()
        if (
            result.ndim != 2
            or not np.isfinite(result).all()
            or np.any(np.linalg.norm(result, axis=1) < 0.9)
        ):
            raise PipelineError("SSCD: неверные признаки")
        return result
