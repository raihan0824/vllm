# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Client errors are answered without re-raising into the ASGI server.

A handler registered only for ``Exception`` runs in Starlette's
ServerErrorMiddleware, which sends the response and then re-raises: uvicorn
logs "Exception in ASGI application" with a traceback for every 400, and the
Prometheus middleware records it as 5xx. The client-error types must be
registered explicitly so ExceptionMiddleware answers them instead.
"""

import httpx
import pytest

from vllm.entrypoints.openai.api_server import build_app
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.exceptions import VLLMValidationError
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.fixture(scope="module")
def app():
    args = make_arg_parser(FlexibleArgumentParser()).parse_args([])
    app = build_app(args, supported_tasks=("generate",))

    @app.get("/_raise/{kind}")
    async def _raise(kind: str):
        if kind == "value":
            raise ValueError("Could not open video stream")
        if kind == "type":
            raise TypeError("TextEncodeInput must be Union[...]")
        if kind == "validation":
            raise VLLMValidationError("Failed to decode video input: x")
        if kind == "overflow":
            raise OverflowError("too large")
        if kind == "notimpl":
            raise NotImplementedError("Only base64 data URLs are supported")
        raise RuntimeError("genuine server bug")

    app.state.args = args
    return app


async def _get(app, path: str, raise_app_exceptions: bool) -> httpx.Response:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.get(path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,code",
    [
        ("value", 400),
        ("type", 400),
        ("validation", 400),
        ("overflow", 400),
        ("notimpl", 501),
    ],
)
async def test_client_errors_do_not_reraise(app, kind, code):
    # raise_app_exceptions=True: anything re-raised past the app fails here,
    # which is the "Exception in ASGI application" traceback in production.
    response = await _get(app, f"/_raise/{kind}", raise_app_exceptions=True)
    assert response.status_code == code
    assert response.json()["error"]["code"] == code


@pytest.mark.asyncio
async def test_server_errors_still_reraise(app):
    """Genuine server bugs keep their 500 and their traceback."""
    with pytest.raises(RuntimeError):
        await _get(app, "/_raise/runtime", raise_app_exceptions=True)
    response = await _get(app, "/_raise/runtime", raise_app_exceptions=False)
    assert response.status_code == 500
