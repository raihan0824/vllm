# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Media that cannot be decoded is a client error (400) with a short reason.

The message names the modality and the reason, never the media URL (presigned
URLs carry credentials) nor object reprs with memory addresses.
"""

import base64
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from vllm.connections import HTTPConnection
from vllm.entrypoints.serve.utils.error_response import create_error_response
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.media import MediaConnector
from vllm.multimodal.media.image import ImageMediaIO

SECRET = "X-Amz-Signature=deadbeefsecret"


def _png(size=(8, 8)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, "red").save(buf, format="PNG")
    return buf.getvalue()


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), "green").save(buf, format="JPEG")
    return buf.getvalue()


def _mp4(num_frames: int = 8) -> bytes:
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 24))
        assert writer.isOpened()
        for i in range(num_frames):
            writer.write(np.full((24, 32, 3), i * 20, dtype=np.uint8))
        writer.release()
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def _data_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


HLS = (
    b"#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:10.0,\n"
    b"https://cdn.example.com/seg0.ts?" + SECRET.encode() + b"\n#EXT-X-ENDLIST\n"
)
GARBAGE = np.random.default_rng(0).bytes(2048)

VIDEO_CASES = {
    "zero-byte": (b"", "the data is empty"),
    "garbage": (GARBAGE, "could not open the video stream"),
    "hls-playlist": (HLS, "HLS (m3u8) playlist"),
    "truncated-mp4": (_mp4()[:300], "could not open the video stream"),
    "png-as-video": (_png(), "corrupt data or unsupported format"),
}
IMAGE_CASES = {
    "zero-byte": (b"", "the data is empty"),
    "garbage": (GARBAGE, "unrecognized image format"),
    "truncated-jpeg": (_jpeg()[:-40], "image file is truncated"),
    "mp4-as-image": (_mp4(), "unrecognized image format"),
}


def _assert_clean_400(exc: BaseException, modality: str, reason: str) -> None:
    assert isinstance(exc, VLLMValidationError), type(exc)
    err = create_error_response(exc).error
    assert err.code == 400
    assert err.message.startswith(f"Failed to decode {modality} input: "), err
    assert reason in err.message, err.message
    for leak in ("0x", "://", "deadbeefsecret", "BytesIO"):
        assert leak not in err.message, err.message


@pytest.mark.parametrize("case", list(VIDEO_CASES))
@pytest.mark.asyncio
async def test_bad_video_data_url_is_400(case):
    data, reason = VIDEO_CASES[case]
    connector = MediaConnector()
    with pytest.raises(VLLMValidationError) as e:
        await connector.fetch_video_async(_data_url("video/mp4", data))
    _assert_clean_400(e.value, "video", reason)
    with pytest.raises(VLLMValidationError) as e:
        connector.fetch_video(_data_url("video/mp4", data))
    _assert_clean_400(e.value, "video", reason)


@pytest.mark.parametrize("case", list(IMAGE_CASES))
@pytest.mark.asyncio
async def test_bad_image_data_url_is_400(case):
    data, reason = IMAGE_CASES[case]
    connector = MediaConnector()
    with pytest.raises(VLLMValidationError) as e:
        await connector.fetch_image_async(_data_url("image/png", data))
    _assert_clean_400(e.value, "image", reason)
    with pytest.raises(VLLMValidationError) as e:
        connector.fetch_image(_data_url("image/png", data))
    _assert_clean_400(e.value, "image", reason)


@pytest.mark.asyncio
async def test_invalid_base64_and_malformed_data_url_are_400():
    connector = MediaConnector()
    with pytest.raises(VLLMValidationError) as e:
        await connector.fetch_video_async("data:video/mp4;base64,@@not*base64")
    _assert_clean_400(e.value, "video", "invalid base64 data")
    with pytest.raises(VLLMValidationError) as e:
        await connector.fetch_image_async("data:image/png,AAAA")
    assert create_error_response(e.value).error.code == 400
    assert "Invalid data URL" in str(e.value)


@pytest.mark.asyncio
async def test_decompression_bomb_is_400_not_500():
    buf = BytesIO()
    Image.new("1", (20000, 20000)).save(buf, format="PNG")  # 400 MP > limit
    connector = MediaConnector()
    with pytest.raises(VLLMValidationError) as e:
        await connector.fetch_image_async(_data_url("image/png", buf.getvalue()))
    _assert_clean_400(e.value, "image", "pixel limit")


@pytest.mark.asyncio
async def test_valid_media_unchanged():
    connector = MediaConnector()
    png = _png((5, 7))
    image = await connector.fetch_image_async(_data_url("image/png", png))
    expected = ImageMediaIO().load_bytes(png)
    assert image.size == (5, 7)
    assert np.array_equal(np.asarray(image), np.asarray(expected))

    frames, meta = await connector.fetch_video_async(_data_url("video/mp4", _mp4()))
    assert frames.shape[0] == 8 and frames.shape[1:] == (24, 32, 3)
    assert meta["total_num_frames"] == 8


def test_server_side_errors_are_not_masked(monkeypatch):
    """A missing decoder dependency is a server problem, not a 400."""

    def _missing_dep(self, data):
        raise ImportError("Please install vllm[audio] for audio support")

    monkeypatch.setattr(ImageMediaIO, "load_bytes", _missing_dep)
    with pytest.raises(ImportError):
        MediaConnector().fetch_image(_data_url("image/png", _png()))


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = HLS if self.path.startswith("/clip") else GARBAGE
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def media_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.mark.asyncio
async def test_undecodable_url_media_is_400_without_url(media_server):
    connector = MediaConnector(connection=HTTPConnection())
    with pytest.raises(VLLMValidationError) as e:
        await connector.fetch_video_async(f"{media_server}/clip.mp4?{SECRET}")
    _assert_clean_400(e.value, "video", "HLS (m3u8) playlist")
    with pytest.raises(VLLMValidationError) as e:
        connector.fetch_image(f"{media_server}/pic.png?{SECRET}")
    _assert_clean_400(e.value, "image", "unrecognized image format")
