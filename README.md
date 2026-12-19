# Вызов инструментов с помощью модели

Иванов Максим Олегович, группа М05-602а

TLDR: На dev исходная модель правильно ответила на 117 запросов из 300, а после дообучения с LoRA на 245 из 300. Итоговый адаптер обучался одну эпоху на 6250 примерах с рангом 16 и alpha 32.

## Установка

Команды выполняются из каталога с `predict.py`.

```bash
python -m pip install -r requirements.txt
url=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools
mkdir -p data
curl -fsSL "$url/data/test_inputs.jsonl" -o data/test_inputs.jsonl
```

## Получение ответов

Скачайте [adapter.zip из релиза hw03](https://github.com/pgn55555/llm-girafeai-course/releases/download/hw03/adapter.zip) в текущий каталог. В архиве лежат веса LoRA и конфигурация адаптера.

```bash
unzip -o adapter.zip -d adapter
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

В каждой строке выходного файла находятся идентификатор запроса и список вызовов. Пустой список означает отказ от вызова, а `null` означает, что ответ не удалось разобрать.

## Обучение

Откройте [train.ipynb](train.ipynb) в Jupyter с GPU и выполните ячейки по порядку.
