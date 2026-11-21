# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import atexit
import binascii
import contextlib
import hashlib
import os
import re
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from typing import Any, TypeVar
from urllib.request import url2pathname

import aiohttp
import numpy as np
import numpy.typing as npt
import pybase64
import requests
import torch
from PIL import Image, UnidentifiedImageError
from urllib3.util import Url, parse_url

import vllm.envs as envs
from vllm.connections import HTTPConnection, global_http_connection
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal.video import get_video_loader_backend_for_processor
from vllm.utils.registry import ExtensionManager

from .audio import AudioEmbeddingMediaIO, AudioMediaIO
from .base import MediaIO
from .image import ImageEmbeddingMediaIO, ImageMediaIO
from .video import VideoMediaIO

logger = init_logger(__name__)

_M = TypeVar("_M")

global_thread_pool = ThreadPoolExecutor(
    max_workers=envs.VLLM_MEDIA_LOADING_THREAD_COUNT
)
atexit.register(global_thread_pool.shutdown)

MEDIA_CONNECTOR_REGISTRY = ExtensionManager()


def _http_status_reason(status: int) -> str:
    # The standard phrase, not the media host's own reason text, which a
    # third-party server controls.
    try:
        return f"HTTP {status} {HTTPStatus(status).phrase}"
    except ValueError:
        return f"HTTP {status}"


def _wrap_media_fetch_error(url_spec: Url, exc: Exception) -> Exception:
    """Map a failure to download media from a URL to a client error (HTTP 400).

    The URL comes from the request, so a dead or unreachable link (any HTTP
    error status from the media host, timeouts, DNS or connection failures)
    is the client's problem, not a server error. Called after the connection's
    own retries are exhausted. Only the host is named in the message: media
    URLs are often presigned and carry credentials in the query string.

    Args:
        url_spec: The parsed media URL.
        exc: The exception raised while downloading it.

    Returns:
        A VLLMValidationError for download failures, else exc unchanged.
    """
    where = f"Failed to fetch media from {url_spec.host or 'URL'}"
    if isinstance(exc, aiohttp.ClientResponseError):
        reason = _http_status_reason(exc.status)
    elif isinstance(exc, requests.exceptions.HTTPError):
        response = exc.response
        if response is None:
            reason = "HTTP error"
        else:
            reason = _http_status_reason(response.status_code)
    elif isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            aiohttp.ServerTimeoutError,
            requests.exceptions.Timeout,
        ),
    ):
        reason = "timed out"
    elif isinstance(
        exc, (aiohttp.ClientConnectionError, requests.exceptions.ConnectionError)
    ):
        reason = "could not connect (DNS or connection error)"
    elif isinstance(exc, (aiohttp.ClientError, requests.exceptions.RequestException)):
        reason = type(exc).__name__
    else:
        return exc
    return VLLMValidationError(f"{where}: {reason}")


# The first bytes of an HLS (m3u8) playlist. A playlist is a text file that
# references media segments by URL, not media itself; the decoders refuse it,
# and it must never be followed (the segment URLs are client-controlled).
_HLS_MAGIC = b"#EXTM3U"
_MAX_DECODE_REASON_LEN = 160
_URL_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
_OBJ_REPR_RE = re.compile(r"\s*<[^<>]* at 0x[0-9a-fA-F]+>")


def _media_modality(media_io: MediaIO) -> str:
    if isinstance(media_io, VideoMediaIO):
        return "video"
    if isinstance(media_io, (ImageMediaIO, ImageEmbeddingMediaIO)):
        return "image"
    if isinstance(media_io, (AudioMediaIO, AudioEmbeddingMediaIO)):
        return "audio"
    return "media"


def _media_decode_reason(exc: Exception, head: bytes | None) -> str:
    """A short, client-safe reason for a media decode failure.

    Args:
        exc: The exception raised by the decoder.
        head: The first bytes of the payload, if known.

    Returns:
        The reason, without URLs or object reprs.
    """
    if head is not None and head.lstrip().startswith(_HLS_MAGIC):
        return (
            "the data is an HLS (m3u8) playlist, not a media file; "
            "send the media file itself"
        )
    if head == b"":
        return "the data is empty"
    if isinstance(exc, binascii.Error):
        return "invalid base64 data"
    if isinstance(exc, Image.DecompressionBombError):
        return "the image dimensions exceed the decoder's pixel limit"
    # Only the messages of the plain decode-error types are client-meaningful;
    # anything else (e.g. numpy casting errors on garbage frames) is not.
    if type(exc) not in (ValueError, OSError, EOFError, UnidentifiedImageError):
        return "corrupt data or unsupported format"
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    msg = msg.removeprefix("Failed to load image: ")
    if msg.startswith("cannot identify image file"):
        return "unrecognized image format or corrupt data"
    if msg == "Could not open video stream":
        return (
            "could not open the video stream "
            "(corrupt data or unsupported container/codec)"
        )
    msg = _OBJ_REPR_RE.sub("", _URL_RE.sub("<url>", msg))
    if not msg:
        return "corrupt data or unsupported format"
    if len(msg) > _MAX_DECODE_REASON_LEN:
        msg = msg[: _MAX_DECODE_REASON_LEN - 3] + "..."
    return msg


def _wrap_media_decode_error(
    media_io: MediaIO, exc: Exception, head: bytes | None
) -> Exception:
    """Map a failure to decode client-provided media to a client error (400).

    The media bytes come from the request, so bytes that cannot be decoded
    (corrupt, truncated, empty, wrong container or codec, a playlist instead
    of a file) are the client's problem. The message names the modality and
    a short reason; never the URL (presigned URLs carry credentials).

    Args:
        media_io: The loader that failed.
        exc: The exception it raised.
        head: The first bytes of the payload, if known.

    Returns:
        A VLLMValidationError, or exc unchanged when it already is a clean
        client error or points at the server (missing dependency, OOM).
    """
    if isinstance(
        exc, (VLLMValidationError, ImportError, MemoryError, NotImplementedError)
    ):
        return exc
    modality = _media_modality(media_io)
    reason = _media_decode_reason(exc, head)
    logger.warning(
        "Rejected undecodable %s input (%s): %s", modality, type(exc).__name__, reason
    )
    return VLLMValidationError(f"Failed to decode {modality} input: {reason}")


def _base64_head(data: str) -> bytes | None:
    try:
        return pybase64.b64decode(data[:16])
    except Exception:
        return None


def _decode_media(
    media_io: MediaIO[_M],
    load: Callable[..., _M],
    *args: Any,
    head: bytes | None = None,
) -> _M:
    """Run a media loader, turning decode failures into 400s."""
    try:
        return load(*args)
    except Exception as e:
        wrapped = _wrap_media_decode_error(media_io, e, head)
        if wrapped is e:
            raise
        raise wrapped from e


def _decode_media_bytes(media_io: MediaIO[_M], data: bytes) -> _M:
    return _decode_media(media_io, media_io.load_bytes, data, head=data[:16])


MODALITY_IO_MAP: dict[str, type[MediaIO]] = {
    "audio": AudioMediaIO,
    "image": ImageMediaIO,
    "video": VideoMediaIO,
}


def merge_media_io_kwargs(
    defaults: dict[str, dict[str, Any]] | None,
    overrides: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    """Merge config-level and per-request media_io_kwargs per modality.

    Each modality key is merged using the corresponding MediaIO subclass's
    ``merge_kwargs``, which may apply modality-specific logic (e.g.
    VideoMediaIO clears cross-dependent fps/num_frames fields).
    """
    if not defaults and not overrides:
        return None
    all_keys = set(defaults or {}) | set(overrides or {})
    merged = {}
    for key in all_keys:
        io_cls = MODALITY_IO_MAP.get(key, MediaIO)
        merged[key] = io_cls.merge_kwargs(
            (defaults or {}).get(key),
            (overrides or {}).get(key),
        )
    return merged or None


@MEDIA_CONNECTOR_REGISTRY.register("http")
class MediaConnector:
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(
        self,
        media_io_kwargs: dict[str, dict[str, Any]] | None = None,
        connection: HTTPConnection = global_http_connection,
        *,
        allowed_local_media_path: str = "",
        allowed_media_domains: list[str] | None = None,
    ) -> None:
        """
        Args:
            media_io_kwargs: Additional args passed to process media
                             inputs, keyed by modalities. For example,
                             to set num_frames for video, set
                             `--media-io-kwargs '{"video":{"num_frames":40}}'`
            connection: HTTP connection client to download media contents.
            allowed_local_media_path: A local directory to load media files from.
            allowed_media_domains: If set, only media URLs that belong to this
                                   domain can be used for multi-modal inputs.
        """
        super().__init__()

        self.media_io_kwargs: dict[str, dict[str, Any]] = (
            media_io_kwargs if media_io_kwargs else {}
        )
        self.connection = connection

        if allowed_local_media_path:
            allowed_local_media_path_ = Path(allowed_local_media_path)

            if not allowed_local_media_path_.exists():
                raise ValueError(
                    "Invalid `--allowed-local-media-path`: The path "
                    f"{allowed_local_media_path_} does not exist."
                )
            if not allowed_local_media_path_.is_dir():
                raise ValueError(
                    "Invalid `--allowed-local-media-path`: The path "
                    f"{allowed_local_media_path_} must be a directory."
                )
        else:
            allowed_local_media_path_ = None

        self.allowed_local_media_path = allowed_local_media_path_
        if allowed_media_domains is None:
            allowed_media_domains = []
        self.allowed_media_domains = allowed_media_domains

        # Media download cache (opt-in via VLLM_MEDIA_CACHE)
        self._media_cache_dir: str | None = None
        self._media_cache_max_bytes: int = 0
        self._media_cache_ttl_secs: float = 0
        media_cache = envs.VLLM_MEDIA_CACHE
        if media_cache:
            try:
                os.makedirs(media_cache, exist_ok=True)
                # Verify the directory is writable before enabling caching
                with tempfile.NamedTemporaryFile(dir=media_cache, delete=True):
                    pass
                self._media_cache_dir = media_cache
                self._media_cache_max_bytes = (
                    envs.VLLM_MEDIA_CACHE_MAX_SIZE_MB * 1024 * 1024
                )
                self._media_cache_ttl_secs = envs.VLLM_MEDIA_CACHE_TTL_HOURS * 3600
                logger.info(
                    "Media cache enabled at %s (max %d MB, TTL %s hours)",
                    media_cache,
                    envs.VLLM_MEDIA_CACHE_MAX_SIZE_MB,
                    envs.VLLM_MEDIA_CACHE_TTL_HOURS,
                )
            except OSError:
                logger.warning(
                    "VLLM_MEDIA_CACHE path %s is not writable, media caching disabled",
                    media_cache,
                )

    def _get_cached_bytes(self, url: str) -> bytes | None:
        """Return cached bytes for a URL, or None if not cached/expired."""
        if not self._media_cache_dir:
            return None
        cache_path = self._media_cache_path(url)
        # Check TTL
        try:
            age = time.time() - cache_path.stat().st_mtime
        except OSError:
            return None
        if age > self._media_cache_ttl_secs:
            cache_path.unlink(missing_ok=True)
            return None
        # Touch mtime for LRU ordering
        try:
            cache_path.touch()
            return cache_path.read_bytes()
        except OSError:
            return None

    def _put_cached_bytes(self, url: str, data: bytes) -> None:
        """Store downloaded bytes and evict if over budget."""
        if not self._media_cache_dir:
            return
        cache_path = self._media_cache_path(url)
        # Atomic write via temp file + rename
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self._media_cache_dir, delete=False
            ) as tmp_file:
                tmp_file.write(data)
                tmp_path = tmp_file.name
            os.rename(tmp_path, str(cache_path))
        except OSError:
            # Another process beat us or disk issue
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    os.remove(tmp_path)
            return
        self._maybe_evict(exclude=cache_path)

    def _maybe_evict(self, exclude: Path | None = None) -> None:
        """Evict expired entries first, then LRU until under size limit."""
        cache_dir = Path(self._media_cache_dir)  # type: ignore[arg-type]
        entries = []
        expired = []
        total_size = 0
        now = time.time()
        for f in cache_dir.iterdir():
            if f.name.startswith("."):
                continue
            try:
                stat = f.stat()
            except OSError:
                continue
            age = now - stat.st_mtime
            if age > self._media_cache_ttl_secs:
                expired.append(f)
                continue
            total_size += stat.st_size
            # Never evict the file we just wrote
            if exclude is not None and f.name == exclude.name:
                continue
            entries.append((stat.st_mtime, stat.st_size, f))

        # Evict items according to LRU policy
        entries.sort(key=lambda e: e[0], reverse=True)
        while total_size > self._media_cache_max_bytes and entries:
            mtime, size, f = entries.pop()
            expired.append(f)
            total_size -= size

        for f in expired:
            f.unlink(missing_ok=True)

    def _media_cache_path(self, url: str) -> Path:
        url_hash = hashlib.sha256(url.encode()).hexdigest()[:20]
        ext = Path(url.split("?", 1)[0]).suffix or ""
        return Path(self._media_cache_dir) / f"{url_hash}{ext}"  # type: ignore[arg-type]

    def _load_data_url(
        self,
        url: str,
        media_io: MediaIO[_M],
    ) -> _M:  # type: ignore[type-var]
        # Format per RFC 2397:
        # data:[<mediatype>][;base64],<data>
        try:
            data_spec, data = url[5:].split(",", 1)
            media_type, data_type = data_spec.split(";", 1)
        except ValueError as e:
            raise VLLMValidationError(
                "Invalid data URL: expected 'data:<media type>;base64,<data>'"
            ) from e

        if data_type != "base64":
            msg = "Only base64 data URLs are supported for now."
            raise NotImplementedError(msg)

        return _decode_media(
            media_io,
            media_io.load_base64,
            media_type,
            data,
            head=_base64_head(data),
        )

    def _load_file_url(
        self,
        url_spec: Url,
        media_io: MediaIO[_M],
    ) -> _M:  # type: ignore[type-var]
        allowed_local_media_path = self.allowed_local_media_path
        if allowed_local_media_path is None:
            raise RuntimeError(
                "Cannot load local files without `--allowed-local-media-path`."
            )

        url_spec_path = url_spec.path or ""
        url_spec_netloc = url_spec.netloc or ""
        filepath = Path(url2pathname(url_spec_netloc + url_spec_path))
        if allowed_local_media_path not in filepath.resolve().parents:
            raise ValueError(
                f"The file path {filepath} must be a subpath "
                f"of `--allowed-local-media-path {allowed_local_media_path}`."
            )

        return _decode_media(media_io, media_io.load_file, filepath)

    def _assert_url_in_allowed_media_domains(self, url_spec: Url) -> None:
        if (
            self.allowed_media_domains
            and url_spec.hostname not in self.allowed_media_domains
        ):
            raise ValueError(
                f"The URL must be from one of the allowed domains: "
                f"{self.allowed_media_domains}. Input URL domain: "
                f"{url_spec.hostname}"
            )

    def load_from_url(
        self,
        url: str,
        media_io: MediaIO[_M],
        *,
        fetch_timeout: int | None = None,
    ) -> _M:  # type: ignore[type-var]
        if url[:5].lower() == "data:":
            return self._load_data_url(url, media_io)

        url_spec = parse_url(url)

        if url_spec.scheme and url_spec.scheme.startswith("http"):
            self._assert_url_in_allowed_media_domains(url_spec)

            cached = self._get_cached_bytes(url)
            if cached is not None:
                return _decode_media_bytes(media_io, cached)

            connection = self.connection
            try:
                data = connection.get_bytes(
                    url_spec.url,
                    timeout=fetch_timeout,
                    allow_redirects=envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS,
                )
            except Exception as e:
                wrapped = _wrap_media_fetch_error(url_spec, e)
                if wrapped is e:
                    raise
                raise wrapped from e

            self._put_cached_bytes(url, data)
            return _decode_media_bytes(media_io, data)

        if url_spec.scheme == "file":
            return self._load_file_url(url_spec, media_io)

        msg = "The URL must be either a HTTP, data or file URL."
        raise ValueError(msg)

    async def load_from_url_async(
        self,
        url: str,
        media_io: MediaIO[_M],
        *,
        fetch_timeout: int | None = None,
    ) -> _M:
        loop = asyncio.get_running_loop()

        if url[:5].lower() == "data:":
            future = loop.run_in_executor(
                global_thread_pool, self._load_data_url, url, media_io
            )
            return await future

        url_spec = parse_url(url)

        if url_spec.scheme and url_spec.scheme.startswith("http"):
            self._assert_url_in_allowed_media_domains(url_spec)

            cached = await loop.run_in_executor(
                global_thread_pool, self._get_cached_bytes, url
            )
            if cached is not None:
                future = loop.run_in_executor(
                    global_thread_pool, _decode_media_bytes, media_io, cached
                )
                return await future

            connection = self.connection
            try:
                data = await connection.async_get_bytes(
                    url_spec.url,
                    timeout=fetch_timeout,
                    allow_redirects=envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS,
                )
            except Exception as e:
                wrapped = _wrap_media_fetch_error(url_spec, e)
                if wrapped is e:
                    raise
                raise wrapped from e

            await loop.run_in_executor(
                global_thread_pool, self._put_cached_bytes, url, data
            )
            future = loop.run_in_executor(
                global_thread_pool, _decode_media_bytes, media_io, data
            )
            return await future

        if url_spec.scheme == "file":
            future = loop.run_in_executor(
                global_thread_pool, self._load_file_url, url_spec, media_io
            )
            return await future
        msg = "The URL must be either a HTTP, data or file URL."
        raise ValueError(msg)

    def fetch_audio(
        self,
        audio_url: str,
    ) -> tuple[np.ndarray, int | float]:
        """
        Load audio from a URL.
        """
        audio_io = AudioMediaIO(**self.media_io_kwargs.get("audio", {}))

        return self.load_from_url(
            audio_url,
            audio_io,
            fetch_timeout=envs.VLLM_AUDIO_FETCH_TIMEOUT,
        )

    async def fetch_audio_async(
        self,
        audio_url: str,
    ) -> tuple[np.ndarray, int | float]:
        """
        Asynchronously fetch audio from a URL.
        """
        audio_io = AudioMediaIO(**self.media_io_kwargs.get("audio", {}))

        return await self.load_from_url_async(
            audio_url,
            audio_io,
            fetch_timeout=envs.VLLM_AUDIO_FETCH_TIMEOUT,
        )

    def fetch_image(
        self,
        image_url: str,
        *,
        image_mode: str = "RGB",
    ) -> Image.Image:
        """
        Load a PIL image from an HTTP or base64 data URL.

        By default, the image is converted into RGB format.
        """
        image_io = ImageMediaIO(
            image_mode=image_mode, **self.media_io_kwargs.get("image", {})
        )

        try:
            return self.load_from_url(
                image_url,
                image_io,
                fetch_timeout=envs.VLLM_IMAGE_FETCH_TIMEOUT,
            )
        except UnidentifiedImageError as e:
            # convert to ValueError to be properly caught upstream
            raise ValueError(str(e)) from e

    async def fetch_image_async(
        self,
        image_url: str,
        *,
        image_mode: str = "RGB",
    ) -> Image.Image:
        """
        Asynchronously load a PIL image from an HTTP or base64 data URL.

        By default, the image is converted into RGB format.
        """
        image_io = ImageMediaIO(
            image_mode=image_mode, **self.media_io_kwargs.get("image", {})
        )

        try:
            return await self.load_from_url_async(
                image_url,
                image_io,
                fetch_timeout=envs.VLLM_IMAGE_FETCH_TIMEOUT,
            )
        except UnidentifiedImageError as e:
            # convert to ValueError to be properly caught upstream
            raise ValueError(str(e)) from e

    def fetch_video(
        self,
        video_url: str,
        *,
        image_mode: str = "RGB",
        video_processor: str | None = None,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        """
        Load video from an HTTP or base64 data URL.
        """
        image_io = ImageMediaIO(
            image_mode=image_mode, **self.media_io_kwargs.get("image", {})
        )
        video_io_kwargs = dict(self.media_io_kwargs.get("video", {}))
        if "video_backend" not in video_io_kwargs and (
            video_backend := get_video_loader_backend_for_processor(video_processor)
        ):
            video_io_kwargs["video_backend"] = video_backend
        video_io = VideoMediaIO(image_io, **video_io_kwargs)

        return self.load_from_url(
            video_url,
            video_io,
            fetch_timeout=envs.VLLM_VIDEO_FETCH_TIMEOUT,
        )

    async def fetch_video_async(
        self,
        video_url: str,
        *,
        image_mode: str = "RGB",
        video_processor: str | None = None,
    ) -> tuple[npt.NDArray, dict[str, Any]]:
        """
        Asynchronously load video from an HTTP or base64 data URL.

        By default, the image is converted into RGB format.
        """
        image_io = ImageMediaIO(
            image_mode=image_mode, **self.media_io_kwargs.get("image", {})
        )
        video_io_kwargs = dict(self.media_io_kwargs.get("video", {}))
        if "video_backend" not in video_io_kwargs and (
            video_backend := get_video_loader_backend_for_processor(video_processor)
        ):
            video_io_kwargs["video_backend"] = video_backend
        video_io = VideoMediaIO(image_io, **video_io_kwargs)

        return await self.load_from_url_async(
            video_url,
            video_io,
            fetch_timeout=envs.VLLM_VIDEO_FETCH_TIMEOUT,
        )

    def fetch_image_embedding(
        self,
        data: str,
    ) -> torch.Tensor:
        """
        Load image embedding from a URL.
        """
        image_embedding_io = ImageEmbeddingMediaIO()

        return image_embedding_io.load_base64("", data)

    def fetch_audio_embedding(
        self,
        data: str,
    ) -> torch.Tensor:
        """
        Load audio embedding from a URL.
        """
        audio_embedding_io = AudioEmbeddingMediaIO()

        return audio_embedding_io.load_base64("", data)
