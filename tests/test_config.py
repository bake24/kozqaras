from __future__ import annotations

import pytest
from pydantic import ValidationError

from kab.adapters import Adapter, build_adapter
from kab.config import ModelsFile, load_models, load_prompt
from kab.schemas import QuestionLang


def test_repo_models_yaml_is_valid() -> None:
    models = load_models()
    keys = {m.key for m in models.models}
    assert {"gpt-6.2-sol", "gemini-4-carbon", "qolda-4b", "qwen3-vl-4b"} <= keys
    # v0 по плану: 2 облачные + Qolda + Qwen3-VL 4B; обе малые в сборке Q8 (решение 24 ноября)
    v0 = {m.key for m in models.models if m.in_v0}
    assert v0 == {"gpt-6.2-sol", "gemini-4-carbon", "qolda-4b-q8", "qwen3-vl-4b-q8"}


def test_every_model_builds_an_adapter() -> None:
    for m in load_models().models:
        assert isinstance(build_adapter(m), Adapter)


def test_params_override_defaults() -> None:
    models = ModelsFile.model_validate(
        {
            "defaults": {"temperature": 0, "max_tokens": 128},
            "models": [
                {
                    "key": "m",
                    "group": "cloud",
                    "adapter": "openai_compat",
                    "params": {"max_tokens": 32},
                },
            ],
        }
    )
    p = models.params_for(models.get("m"))
    assert (p.temperature, p.max_tokens) == (0.0, 32)


def test_duplicate_model_keys_rejected() -> None:
    m = {"key": "m", "group": "cloud", "adapter": "openai_compat"}
    with pytest.raises(ValidationError, match="Повторяющиеся"):
        ModelsFile.model_validate({"models": [m, m]})


def test_missing_model_id_blocks_run() -> None:
    cfg = load_models().get("claude-flagship")
    if cfg.model_id is None:
        with pytest.raises(ValueError, match="model_id"):
            cfg.require_model_id()


def test_openrouter_models_never_share_data() -> None:
    """Каждая модель через OpenRouter: провайдер закреплён, данные не собираются (23 ноября)."""
    for m in load_models().models:
        if m.base_url and "openrouter.ai" in m.base_url:
            prov = m.extra["provider"]
            assert prov["data_collection"] == "deny" and prov["zdr"] is True, m.key
            assert prov["allow_fallbacks"] is False and prov["order"], m.key
            assert not m.model_id.endswith(":free"), m.key  # бесплатные учатся на запросах
            assert m.est_usd_per_request is not None, m.key


def test_prompt_p1_has_all_languages() -> None:
    p = load_prompt("p1")
    assert set(p.system) == set(QuestionLang)
    assert p.unanswerable[QuestionLang.KK] == "анықтау мүмкін емес"


@pytest.mark.parametrize("key", ["qolda-4b-q8", "qolda-4b-f16"])
def test_local_qolda_has_thinking_off_and_listens_on_localhost(key: str) -> None:
    m = load_models().get(key)
    # карточка Qolda требует явный enable_thinking; размышление выключаем, как у всех
    assert m.extra["chat_template_kwargs"] == {"enable_thinking": False}
    assert m.base_url is not None and m.base_url.startswith("http://127.0.0.1:")
    assert m.group.value != "cloud" and m.api_key_env is None


def test_local_qolda_builds_differ_only_in_weights_file() -> None:
    # F16 нужна как эталон для Q8: всё, кроме файла весов и порта, должно совпадать
    mf = load_models()
    q8, f16 = mf.get("qolda-4b-q8"), mf.get("qolda-4b-f16")
    assert mf.params_for(q8) == mf.params_for(f16)
    assert q8.extra["chat_template_kwargs"] == f16.extra["chat_template_kwargs"]
    assert q8.model_id.rsplit("/", 1)[0] == f16.model_id.rsplit("/", 1)[0]
    assert q8.base_url != f16.base_url


def test_p2_is_frozen_and_p1_stays_draft() -> None:
    # 24 ноября: казахский текст p2 проверен носителем, p2 заморожен; p1 остаётся черновиком
    assert load_prompt("p2").status.value == "frozen"
    assert load_prompt("p1").status.value == "draft"
