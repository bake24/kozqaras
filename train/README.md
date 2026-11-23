# Дообучение (этап 5)

Запускается на RunPod (Linux, CUDA), не локально. Окружение облака отдельное:
torch, transformers, peft, bitsandbytes, vllm в основной pyproject.toml не входят.

Перед любым обучением:
1. Пройдена проверка пути до телефона (задача 5.1).
2. `uv run kab check-leaks` зелёный (задача 4.7).

Каждый запуск пишет в results/train/: конфиг, сид, версию данных (sha256 splits.json),
кривую потерь.
