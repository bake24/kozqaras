"""Адаптер на OpenAI-совместимый Chat Completions API. Задача 3.2.

Покрывает OpenRouter (основной путь к облачным моделям, решение 23 ноября), OpenAI,
Gemini (совместимая точка входа), vLLM и llama-server. Документация OpenRouter
сверена 23 ноября: openrouter.ai/docs (provider-selection, reasoning-tokens, errors).

Запрос:
- system = промпт на языке вопроса; user = [вопрос, фото] (текст перед картинкой —
  совет OpenRouter). Фото из data/work/ через VisionRequest.image(): длинная сторона
  ≤ max_image_side (3.3, 2048 px для всех), data URL base64. detail не отправляем:
  размер задаём мы, а не провайдер;
- temperature, max_tokens, seed из конфига (3.3). temperature или seed = null — параметр
  не отправляется: часть моделей с размышлением его не принимает;
- всё из extra модели, кроме ключей самого адаптера (LOCAL_EXTRA), уходит в тело запроса
  как есть. Для OpenRouter это provider {order, allow_fallbacks: false, data_collection: deny,
  zdr: true, require_parameters: true} и reasoning {effort}.

Ключи адаптера в extra:
- max_image_bytes: фото (после уменьшения) больше — ошибка до отправки, запрос не тратится;
- token_param: max_tokens (по умолчанию) или max_completion_tokens (прямой API OpenAI);
- timeout_s (120), max_retries (2): SDK сам повторяет 429 и 5xx.

Ответ: текст, model (что реально ответило), provider (у OpenRouter), usage (токены, cost),
finish_reason. Пустой ответ — ошибка, а не ответ модели: обычно размышление съело весь
max_tokens (finish_reason=length). OpenRouter может прислать ошибку в теле при HTTP 200:
поле error проверяется.
"""

from __future__ import annotations

import base64
import time
from typing import TYPE_CHECKING, Any

import httpx2

from kab.adapters.base import Completion, VisionRequest
from kab.config import ModelConfig
from kab.images import SentImage

if TYPE_CHECKING:
    from openai import OpenAI

LOCAL_EXTRA = frozenset({"max_image_bytes", "token_param", "timeout_s", "max_retries"})


class AdapterError(RuntimeError):
    """Ответ не получен или негоден. Раннер пишет строку с ошибкой и повторит её позже."""


class OpenAICompatAdapter:
    def __init__(
        self,
        cfg: ModelConfig,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: httpx2.Client | None = None,
    ) -> None:
        from kab.settings import get_settings

        settings = get_settings()
        if api_key is None and cfg.api_key_env:
            api_key = settings.get(cfg.api_key_env)
        self.cfg = cfg
        self.base_url = (
            base_url
            or cfg.base_url
            or (cfg.base_url_env and settings.get(cfg.base_url_env))
            or None
        )
        self.extra_body = {k: v for k, v in cfg.extra.items() if k not in LOCAL_EXTRA}
        self.max_image_bytes: int | None = cfg.extra.get("max_image_bytes")
        self.token_param: str = cfg.extra.get("token_param", "max_tokens")
        if self.token_param not in ("max_tokens", "max_completion_tokens"):
            raise AdapterError(
                f"token_param: max_tokens или max_completion_tokens, а не {self.token_param}"
            )
        self._api_key = api_key
        self._http_client = http_client
        self._client: OpenAI | None = None

    @property
    def client(self) -> OpenAI:
        """Клиент создаётся при первом запросе: собрать адаптер можно и без адреса сервера."""
        from openai import OpenAI

        if self._client is None:
            if not self.base_url:
                raise AdapterError(
                    f"У модели {self.cfg.key} нет base_url (или {self.cfg.base_url_env} в .env)"
                )
            self._client = OpenAI(
                api_key=self._api_key or "EMPTY",  # своему vLLM ключ может быть не нужен
                base_url=self.base_url,
                timeout=float(self.cfg.extra.get("timeout_s", 120)),
                max_retries=int(self.cfg.extra.get("max_retries", 2)),
                http_client=self._http_client,
            )
        return self._client

    def messages(self, request: VisionRequest, image: SentImage) -> list[dict[str, Any]]:
        url = f"data:{image.mime};base64,{base64.b64encode(image.data).decode('ascii')}"
        return [
            {"role": "system", "content": request.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.question},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            },
        ]

    def complete(self, request: VisionRequest) -> Completion:
        try:
            image = request.image()
        except ValueError as e:
            raise AdapterError(str(e)) from e
        if self.max_image_bytes is not None and len(image.data) > self.max_image_bytes:
            raise AdapterError(
                f"Фото {len(image.data)} байт больше лимита модели {self.max_image_bytes}: "
                "не отправлено"
            )
        p = request.params
        kwargs: dict[str, Any] = {
            "model": self.cfg.require_model_id(),
            "messages": self.messages(request, image),
            self.token_param: p.max_tokens,
        }
        if p.temperature is not None:
            kwargs["temperature"] = p.temperature
        if p.seed is not None:
            kwargs["seed"] = p.seed

        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs, extra_body=self.extra_body or None)
        latency = time.perf_counter() - t0

        extra = resp.model_extra or {}
        if extra.get("error"):
            raise AdapterError(f"Ошибка в теле ответа: {extra['error']}")
        if not resp.choices:
            raise AdapterError("В ответе нет choices")
        choice = resp.choices[0]
        text = choice.message.content or ""
        if not text.strip():
            raise AdapterError(
                f"Пустой ответ (finish_reason={choice.finish_reason}). При length размышление "
                "съело max_tokens: увеличь max_tokens или снизь reasoning.effort."
            )
        usage = resp.usage.model_dump(exclude_none=True) if resp.usage else {}
        return Completion(
            text=text,
            latency_s=latency,
            model_id_reported=resp.model,
            provider=extra.get("provider"),
            usage=usage,
            finish_reason=choice.finish_reason,
        )
