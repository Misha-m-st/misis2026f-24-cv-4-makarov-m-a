#!/usr/bin/env bash
set -Eeuo pipefail
trap 'code=$?; printf "\nОшибка на строке %s, код %s. Последующие этапы не запущены.\n" "$LINENO" "$code" >&2' ERR
cd /home/mikhail/dev/cutie_v1/misis2026f-24-cv-4-makarov-m-a

for target in data/training-v3 results/v3-training-plan results/v3-training results/v3-baseline results/v3-finetuned; do
  if [[ -e "$target" ]]; then
    printf 'Каталог уже существует: %s. Выберите новые имена результатов.\n' "$target" >&2
    exit 2
  fi
done

printf '\n[%s] Экспорт train v3\n' "$(date -Is)"
uv run document-vos tools export-training \
  --manifest data/split-v3/train.jsonl --split-dir data/split-v3 \
  --seq-length 8 --workers 4 --output data/training-v3

printf '\n[%s] Проверка плана обучения\n' "$(date -Is)"
uv run document-vos train \
  --export data/training-v3 --cutie-root external/Cutie \
  --weights weights/cutie-base-mega.pth --output results/v3-training-plan --plan

printf '\n[%s] Обучение\n' "$(date -Is)"
uv run document-vos train \
  --export data/training-v3 --cutie-root external/Cutie \
  --weights weights/cutie-base-mega.pth --output results/v3-training

printf '\n[%s] Предсказания базовой модели\n' "$(date -Is)"
uv run document-vos tools infer \
  --config config.yaml --manifest data/split-v3/validation.jsonl \
  --split-dir data/split-v3 --scope validation --cutie-root external/Cutie \
  --weights weights/cutie-base-mega.pth --device cuda --output results/v3-baseline

printf '\n[%s] Предсказания обученной модели\n' "$(date -Is)"
uv run document-vos tools infer \
  --config config.yaml --manifest data/split-v3/validation.jsonl \
  --split-dir data/split-v3 --scope validation --cutie-root external/Cutie \
  --weights results/v3-training/checkpoints-1/official/documents_main_training_last.pth \
  --training-run results/v3-training/checkpoints-1 --device cuda --output results/v3-finetuned

printf '\n[%s] Все пять этапов завершены.\n' "$(date -Is)"
