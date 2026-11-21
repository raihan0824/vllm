# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build-time check for media-decode-400: an HLS playlist sent as a video is a
400 naming neither the URL nor its token, and ValueError is registered."""

import base64
import inspect

from vllm.entrypoints.openai import api_server
from vllm.entrypoints.serve.utils.error_response import create_error_response
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.media import MediaConnector

assert "app.exception_handler(ValueError)(exception_handler)" in inspect.getsource(
    api_server.build_app
)
hls = b"#EXTM3U\n#EXTINF:10,\nhttps://cdn.example.com/s.ts?token=SECRET\n"
url = "data:video/mp4;base64," + base64.b64encode(hls).decode()
try:
    MediaConnector().fetch_video(url)
    raise SystemExit("an HLS playlist decoded as a video")
except VLLMValidationError as e:
    err = create_error_response(e).error
assert err.code == 400, err
assert "HLS" in err.message, err
assert "SECRET" not in err.message and "://" not in err.message, err
print("media-decode-400 patch verified:", err.message)
