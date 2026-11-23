"""Загрузка configs/models.yaml, question_templates.yaml и prompts/<версия>.yaml с валидацией."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from kab.paths import MODELS_YAML, PROMPTS, QUESTION_TEMPLATES_YAML
from kab.schemas import (
    TEMPLATE_ID_PATTERN,
    Category,
    PromptStatus,
    QuestionLang,
    TargetLang,
    TaskType,
)


class AdapterKind(StrEnum):
    OPENAI_COMPAT = "openai_compat"  # OpenAI, Gemini, Anthropic, vLLM, llama-server
    TRANSFORMERS = "transformers"  # модели, которые vLLM не обслуживает (Qolda)
    OCR = "ocr"  # базовый уровень без VLM


class ModelGroup(StrEnum):
    CLOUD = "cloud"
    KAZAKH = "kazakh"
    SMALL_OPEN = "small_open"
    NO_VLM = "no_vlm"


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GenerationParams(_Cfg):
    """Параметры генерации (3.3). None = параметр не отправляется (модель его не принимает)."""

    temperature: float | None = 0.0
    max_tokens: int = Field(default=128, gt=0)
    seed: int | None = 0
    # длинная сторона фото, которое уходит модели (kab/images.py); None = как есть
    max_image_side: int | None = Field(default=2048, gt=0)


class ModelConfig(_Cfg):
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    group: ModelGroup
    adapter: AdapterKind
    model_id: str | None = None  # точный ID; для облачных записывается в день прогона
    base_url: str | None = None
    base_url_env: str | None = None  # для своих серверов: адрес берётся из .env
    api_key_env: str | None = None
    in_v0: bool = False
    # Оценка цены одного запроса в долларах (фото + вопрос + ответ). У облачной модели
    # обязательна для --execute: раннер не начнёт прогон дороже лимита (CLAUDE.md, $5).
    est_usd_per_request: float | None = Field(default=None, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)  # переопределяет defaults
    extra: dict[str, Any] = Field(default_factory=dict)  # параметры конкретного адаптера
    notes: str = ""

    def require_model_id(self) -> str:
        if not self.model_id:
            raise ValueError(
                f"У модели {self.key!r} не задан model_id. "
                "Запиши точный ID в configs/models.yaml перед прогоном."
            )
        return self.model_id


class ModelsFile(_Cfg):
    defaults: GenerationParams = GenerationParams()
    models: tuple[ModelConfig, ...]

    @model_validator(mode="after")
    def _unique_keys(self) -> ModelsFile:
        keys = [m.key for m in self.models]
        dupes = {k for k in keys if keys.count(k) > 1}
        if dupes:
            raise ValueError(f"Повторяющиеся ключи моделей: {sorted(dupes)}")
        return self

    def get(self, key: str) -> ModelConfig:
        for m in self.models:
            if m.key == key:
                return m
        raise KeyError(f"Модель {key!r} не найдена в models.yaml")

    def params_for(self, model: ModelConfig) -> GenerationParams:
        return GenerationParams.model_validate({**self.defaults.model_dump(), **model.params})


class PromptSet(_Cfg):
    version: str = Field(pattern=r"^[a-z0-9._-]+$")
    status: PromptStatus = PromptStatus.DRAFT
    system: dict[QuestionLang, str]
    unanswerable: dict[QuestionLang, str]

    @model_validator(mode="after")
    def _all_langs(self) -> PromptSet:
        for name in ("system", "unanswerable"):
            missing = set(QuestionLang) - set(getattr(self, name))
            if missing:
                raise ValueError(f"В {name} нет языков: {sorted(missing)}")
        return self


class QuestionTemplate(_Cfg):
    """Один шаблон вопроса на трёх языках (задача 2.1)."""

    id: str = Field(pattern=TEMPLATE_ID_PATTERN)
    category: Category
    task_type: TaskType  # тип вопроса; unanswerable ставится в разметке, не здесь
    target_langs: tuple[TargetLang, ...] = Field(min_length=1)
    kk: str = Field(min_length=1)
    ru: str = Field(min_length=1)
    en: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> QuestionTemplate:
        if self.id.split(".")[0] != self.category.value:
            raise ValueError(
                f"id {self.id!r} должен начинаться с категории {self.category.value!r}"
            )
        if self.task_type is TaskType.UNANSWERABLE:
            raise ValueError("task_type шаблона не может быть unanswerable")
        if self.task_type is TaskType.YES_NO:
            if self.target_langs != (TargetLang.NONE,):
                raise ValueError("у вопроса yes_no target_langs: [none] — текста на фото нет")
        elif TargetLang.NONE in self.target_langs:
            raise ValueError("none бывает языком ответа только у вопроса yes_no")
        if len(set(self.target_langs)) != len(self.target_langs):
            raise ValueError("Повторы в target_langs")
        return self

    def question(self, lang: QuestionLang) -> str:
        return getattr(self, lang.value)

    @property
    def unanswerable_lang(self) -> TargetLang:
        """target_lang примера без ответа: язык шаблона, если он один, иначе none."""
        return self.target_langs[0] if len(self.target_langs) == 1 else TargetLang.NONE


class TemplateSet(_Cfg):
    version: str = Field(pattern=r"^[a-z0-9._-]+$")
    status: str = "draft"
    templates: tuple[QuestionTemplate, ...]

    @model_validator(mode="after")
    def _unique(self) -> TemplateSet:
        for name in ("id", "kk", "ru", "en"):
            values = [getattr(t, name) for t in self.templates]
            dupes = sorted({v for v in values if values.count(v) > 1})
            if dupes:
                raise ValueError(f"Повторы в шаблонах, поле {name}: {dupes}")
        return self

    def get(self, template_id: str) -> QuestionTemplate | None:
        return next((t for t in self.templates if t.id == template_id), None)


def _load_yaml(path: Path) -> Any:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_models(path: Path = MODELS_YAML) -> ModelsFile:
    return ModelsFile.model_validate(_load_yaml(path))


def load_templates(path: Path = QUESTION_TEMPLATES_YAML) -> TemplateSet:
    return TemplateSet.model_validate(_load_yaml(path))


def load_prompt(version: str, prompts_dir: Path = PROMPTS) -> PromptSet:
    prompt = PromptSet.model_validate(_load_yaml(prompts_dir / f"{version}.yaml"))
    if prompt.version != version:
        raise ValueError(f"Имя файла {version!r} не совпадает с version={prompt.version!r}")
    return prompt
