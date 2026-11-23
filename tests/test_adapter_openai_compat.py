"""Адаптер OpenAI-совместимого API (задача 3.2) на подменённом HTTP: без сети и расходов."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from PIL import Image

from kab.adapters.base import VisionRequest
from kab.adapters.openai_compat import AdapterError, OpenAICompatAdapter
from kab.config import GenerationParams, ModelConfig

OPENROUTER_EXTRA = {
    "provider": {
        "order": ["openai"],
        "allow_fallbacks": False,
        "data_collection": "deny",
        "zdr": True,
        "require_parameters": True,
    },
    "reasoning": {"effort": "low"},
    "max_retries": 0,
}


def ok_body(content: str | None = "Дәріхана", **extra: Any) -> dict[str, Any]:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-x-2026-11-01",
        "provider": "OpenAI",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop" if content else "length",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": 1500,
            "completion_tokens": 40,
            "total_tokens": 1540,
            "cost": 0.0042,
            "completion_tokens_details": {"reasoning_tokens": 32},
        },
    } | extra


class Server:
    """Подменённый HTTP: запоминает запросы, отвечает заданным телом и статусом."""

    def __init__(self, body: dict[str, Any] | None = None, status: int = 200) -> None:
        self.body = body if body is not None else ok_body()
        self.status = status
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(self.status, json=self.body)


def make(
    tmp_path: Path, server: Server, extra: dict[str, Any] | None = None, **params: Any
) -> tuple[OpenAICompatAdapter, VisionRequest]:
    cfg = ModelConfig(
        key="or-test",
        group="cloud",
        adapter="openai_compat",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        model_id="openai/gpt-x",
        extra=OPENROUTER_EXTRA if extra is None else extra,
    )
    adapter = OpenAICompatAdapter(
        cfg, api_key="test-key", http_client=httpx2.Client(transport=httpx2.MockTransport(server))
    )
    img = tmp_path / "kab_000001.jpg"
    Image.new("RGB", (8, 6), (200, 30, 30)).save(img, "JPEG")
    req = VisionRequest(
        image_path=img,
        system_prompt="Отвечай коротко.",
        question="Прочитай надпись.",
        params=GenerationParams.model_validate(
            {"temperature": 0, "max_tokens": 128, "seed": 0} | params
        ),
    )
    return adapter, req


def test_request_shape_for_openrouter(tmp_path: Path) -> None:
    server = Server()
    adapter, req = make(tmp_path, server)
    adapter.complete(req)
    body = server.requests[0]
    assert body["model"] == "openai/gpt-x"
    assert (body["temperature"], body["max_tokens"], body["seed"]) == (0, 128, 0)
    assert body["provider"]["data_collection"] == "deny" and body["provider"]["zdr"] is True
    assert body["provider"]["allow_fallbacks"] is False
    assert body["reasoning"] == {"effort": "low"}
    assert "max_retries" not in body  # ключи адаптера не уходят провайдеру
    system, user = body["messages"]
    assert system == {"role": "system", "content": "Отвечай коротко."}
    text, image = user["content"]
    assert text == {"type": "text", "text": "Прочитай надпись."}  # текст перед картинкой
    url = image["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    sent = base64.b64decode(url.split(",", 1)[1])
    assert sent == (tmp_path / "kab_000001.jpg").read_bytes()  # меньше 2048 px — байт в байт


def test_response_fields(tmp_path: Path) -> None:
    adapter, req = make(tmp_path, Server())
    c = adapter.complete(req)
    assert c.text == "Дәріхана"
    assert c.model_id_reported == "openai/gpt-x-2026-11-01" and c.provider == "OpenAI"
    assert c.finish_reason == "stop"
    assert c.usage["cost"] == pytest.approx(0.0042)
    assert c.usage["completion_tokens_details"]["reasoning_tokens"] == 32


def test_null_temperature_and_seed_are_not_sent(tmp_path: Path) -> None:
    server = Server()
    adapter, req = make(tmp_path, server, temperature=None, seed=None)
    adapter.complete(req)
    assert "temperature" not in server.requests[0] and "seed" not in server.requests[0]


def test_max_completion_tokens_option(tmp_path: Path) -> None:
    server = Server()
    adapter, req = make(
        tmp_path, server, extra={"token_param": "max_completion_tokens", "max_retries": 0}
    )
    adapter.complete(req)
    assert (
        server.requests[0]["max_completion_tokens"] == 128
        and "max_tokens" not in server.requests[0]
    )


def test_empty_answer_is_an_error(tmp_path: Path) -> None:
    adapter, req = make(tmp_path, Server(ok_body(content=None)))
    with pytest.raises(AdapterError, match="length"):
        adapter.complete(req)


def test_error_in_body_with_http_200(tmp_path: Path) -> None:
    body = ok_body(error={"code": 502, "message": "provider_unavailable"})
    adapter, req = make(tmp_path, Server(body))
    with pytest.raises(AdapterError, match="provider_unavailable"):
        adapter.complete(req)


def test_http_error_is_raised(tmp_path: Path) -> None:
    server = Server({"error": {"code": 402, "message": "Insufficient credits"}}, status=402)
    adapter, req = make(tmp_path, server)
    with pytest.raises(openai.APIStatusError):
        adapter.complete(req)


def test_large_photo_is_downscaled_before_sending(tmp_path: Path) -> None:
    server = Server()
    adapter, req = make(tmp_path, server, max_image_side=16)
    Image.new("RGB", (60, 40), (10, 120, 200)).save(req.image_path, "JPEG")
    adapter.complete(req)
    image_url = server.requests[0]["messages"][1]["content"][1]["image_url"]
    assert "detail" not in image_url  # размер задаём мы, не провайдер
    with Image.open(io.BytesIO(base64.b64decode(image_url["url"].split(",", 1)[1]))) as im:
        assert im.size == (16, 11)


def test_not_an_image_is_adapter_error(tmp_path: Path) -> None:
    server = Server()
    adapter, req = make(tmp_path, server)
    req.image_path.write_bytes(b"not a jpeg")
    with pytest.raises(AdapterError, match="Не картинка"):
        adapter.complete(req)
    assert not server.requests


def test_image_over_limit_not_sent(tmp_path: Path) -> None:
    server = Server()
    adapter, req = make(tmp_path, server, extra={"max_image_bytes": 100, "max_retries": 0})
    with pytest.raises(AdapterError, match="не отправлено"):
        adapter.complete(req)
    assert not server.requests


def test_missing_base_url(tmp_path: Path) -> None:
    cfg = ModelConfig(
        key="x", group="small_open", adapter="openai_compat", model_id="m", base_url_env="NOPE_URL"
    )
    adapter = OpenAICompatAdapter(cfg, api_key="k")  # собрать можно, отправить нельзя
    with pytest.raises(AdapterError, match="base_url"):
        _ = adapter.client
