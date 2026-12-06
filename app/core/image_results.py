"""Short-lived generated-image artifacts for clients without native image events."""

from __future__ import annotations

import base64
import binascii
import re
import threading
import time
import uuid
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from app.adapters.imagegen import ImageGenerationResult
from app.config import get_config, get_default
from app.services.logger import get_logger


_app_log = get_logger("app")


_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
_ARTIFACT_RE = re.compile(r"^(?P<token>[0-9a-f]{32})\.(?:png|jpg|webp|gif)$")
_MIME_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}
_lock = threading.Lock()


def _note_cleanup_failure(action: str, path, exc: OSError) -> None:
    """清理属于尽力而为，但失败必须可观测（Q6）。"""
    _app_log.debug("[image_results] %s failed for %s: %s", action, getattr(path, "name", path), exc)


@dataclass(frozen=True)
class StoredImageResult:
    token: str
    path: Path
    mime_type: str


def image_result_directory() -> Path:
    """Resolve the artifact directory relative to config.json by default."""
    config = get_config()
    configured = str(config.config.get("image_result_dir") or "generated_images")
    path = Path(configured)
    if not path.is_absolute():
        path = config.path.parent / path
    return path.resolve()


def _decode_data_uri(result: ImageGenerationResult) -> tuple[bytes, str]:
    value = str(result.data_uri or "")
    match = re.fullmatch(r"data:([^;,]+);base64,(.+)", value, flags=re.DOTALL)
    if not match:
        raise ValueError("generated image result is not a base64 data URI")
    mime_type = match.group(1).lower()
    if mime_type not in _MIME_EXTENSIONS:
        raise ValueError(f"unsupported generated image MIME type: {mime_type}")
    try:
        data = base64.b64decode(match.group(2), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("generated image result contains invalid base64 data") from None
    if not data:
        raise ValueError("generated image result is empty")
    return data, mime_type


def _preview_settings() -> tuple[int, int, int]:
    dimension = max(256, min(4096, int(get_default("image_preview_max_dimension", 1280))))
    quality = max(40, min(95, int(get_default("image_preview_quality", 82))))
    max_bytes = max(64 * 1024, min(4 * 1024 * 1024, int(get_default("image_preview_max_bytes", 800000))))
    return dimension, quality, max_bytes


def image_preview_data_uri(result: ImageGenerationResult) -> str:
    """Return a bounded JPEG preview while preserving the original result."""
    data, _mime_type = _decode_data_uri(result)
    if not get_default("image_preview_enabled", True):
        return result.data_uri
    try:
        dimension, quality, max_bytes = _preview_settings()
        with Image.open(BytesIO(data)) as source:
            max_source_pixels = max(
                1_000_000,
                min(200_000_000, int(get_default("image_preview_max_source_pixels", 40_000_000))),
            )
            if source.width * source.height > max_source_pixels:
                raise Image.DecompressionBombError(
                    f"generated image has {source.width * source.height} pixels; limit is {max_source_pixels}"
                )
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((dimension, dimension), Image.Resampling.LANCZOS)
            while True:
                for current_quality in range(quality, 24, -8):
                    output = BytesIO()
                    image.save(
                        output,
                        format="JPEG",
                        quality=current_quality,
                        optimize=True,
                        progressive=True,
                    )
                    encoded = output.getvalue()
                    if len(encoded) <= max_bytes:
                        return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
                largest_dimension = max(image.size)
                if largest_dimension <= 64:
                    break
                scale = max(64 / largest_dimension, 0.75)
                next_size = tuple(max(1, round(value * scale)) for value in image.size)
                image = image.resize(next_size, Image.Resampling.LANCZOS)
    except (Image.DecompressionBombError, OSError, ValueError):
        # Keep compatibility with providers/tests that return non-decodable
        # placeholder bytes; the original artifact remains available.
        pass
    return result.data_uri


def _cleanup(directory: Path, *, now: float, preserve: set[Path] | None = None) -> None:
    ttl_seconds = max(60, int(get_default("image_result_ttl_seconds", 86400)))
    max_files = max(1, int(get_default("image_result_max_files", 500)))
    preserve = preserve or set()
    artifacts: list[tuple[float, Path]] = []
    for path in directory.iterdir():
        if not path.is_file() or not _ARTIFACT_RE.fullmatch(path.name):
            continue
        try:
            modified = path.stat().st_mtime
        except OSError as exc:
            _note_cleanup_failure("stat", path, exc)
            continue
        if path not in preserve and now - modified > ttl_seconds:
            try:
                path.unlink()
            except OSError as exc:
                _note_cleanup_failure("unlink", path, exc)
            continue
        artifacts.append((modified, path))
    artifacts.sort(key=lambda item: (item[1] in preserve, item[0]), reverse=True)
    keep_count = max(max_files, len(preserve))
    for _, path in artifacts[keep_count:]:
        try:
            path.unlink()
        except OSError as exc:
            _note_cleanup_failure("evict", path, exc)


def store_image_results(
    results: list[ImageGenerationResult], *, directory: Path | None = None
) -> list[StoredImageResult]:
    """Persist normalized image results under unguessable capability tokens."""
    target = (directory or image_result_directory()).resolve()
    target.mkdir(parents=True, exist_ok=True)
    decoded = [_decode_data_uri(result) for result in results]
    stored: list[StoredImageResult] = []
    with _lock:
        try:
            for data, mime_type in decoded:
                token = uuid.uuid4().hex
                path = target / f"{token}.{_MIME_EXTENSIONS[mime_type]}"
                path.write_bytes(data)
                stored.append(StoredImageResult(token=token, path=path, mime_type=mime_type))
            _cleanup(target, now=time.time(), preserve={item.path for item in stored})
        except Exception:
            for item in stored:
                try:
                    item.path.unlink(missing_ok=True)
                except OSError as exc:
                    _note_cleanup_failure("rollback", item.path, exc)
            raise
    return stored


def remove_stored_image_results(results: list[StoredImageResult]) -> None:
    """Best-effort rollback for artifacts from an incomplete image batch."""
    with _lock:
        for result in results:
            try:
                result.path.unlink(missing_ok=True)
            except OSError as exc:
                _note_cleanup_failure("remove", result.path, exc)


def generation_results_from_stored(
    stored: list[StoredImageResult],
    *,
    size: str | None = None,
    quality: str | None = None,
    output_format: str | None = None,
    background: str | None = None,
) -> list[ImageGenerationResult]:
    """Rehydrate normalized results from durable artifacts for idempotent reuse."""
    results = []
    for item in stored:
        data = item.path.read_bytes()
        encoded = base64.b64encode(data).decode("ascii")
        results.append(ImageGenerationResult(
            data_uri=f"data:{item.mime_type};base64,{encoded}",
            mime_type=item.mime_type,
            size=size,
            quality=quality,
            output_format=output_format,
            background=background,
            backend_attempts=0,
        ))
    return results


def find_image_result(token: str, *, directory: Path | None = None) -> StoredImageResult | None:
    """Resolve a capability token without accepting paths or arbitrary filenames."""
    if not _TOKEN_RE.fullmatch(str(token or "")):
        return None
    target = (directory or image_result_directory()).resolve()
    ttl_seconds = max(60, int(get_default("image_result_ttl_seconds", 86400)))
    now = time.time()
    for mime_type, extension in _MIME_EXTENSIONS.items():
        path = target / f"{token}.{extension}"
        if path.is_file():
            try:
                if now - path.stat().st_mtime > ttl_seconds:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as exc:
                        _note_cleanup_failure("expired_find_unlink", path, exc)
                    return None
            except OSError:
                return None
            return StoredImageResult(token=token, path=path, mime_type=mime_type)
    return None


def cleanup_image_results(*, directory: Path | None = None) -> None:
    """Trigger TTL/capacity cleanup on the durable image results directory."""
    target = (directory or image_result_directory()).resolve()
    if not target.is_dir():
        return
    with _lock:
        _cleanup(target, now=time.time())
