# DPO и GRPO на математике

Иванов Максим Олегович, группа М05-602а

## Установка

Выполняйте команды в каталоге с ноутбуком.

```bash
python -m pip install -r requirements.txt
```

## Обучение

Откройте [train.ipynb](train.ipynb) в Jupyter с GPU и выполняйте ячейки.


## Воспроизведение ответов

Скачайте архивы [DPO](https://github.com/pgn55555/llm-girafeai-course/releases/download/hw04/dpo.zip) и [GRPO](https://github.com/pgn55555/llm-girafeai-course/releases/download/hw04/grpo.zip) в текущий каталог. Распакуйте адаптеры и загрузите тестовые задачи.

```bash
unzip -o dpo.zip -d dpo
unzip -o grpo.zip -d grpo
mkdir -p data
curl -fsSL https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo/data/test_inputs.jsonl -o data/test_inputs.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

В поле `text` записывается весь ответ модели. В поле `answer` сохраняется первое число после `####` или `null`, если подходящего числа нет.
