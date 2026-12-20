import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = 'Qwen/Qwen3.5-0.8B'
limit = 256
instruction = (
    'Solve the math problem in a few short steps. Show the calculations. '
    'End with a separate line containing #### followed by the final number only. '
    'For example, if the answer is 18, the last line must be:\n#### 18'
)


def extract_answer(text):
    # Правило из score.py курса, чтобы predict.py работал отдельно.
    match = re.search(r'####\s*(-?)\s*\$?\s*(-?)\s*(\d[\d,]*(?:\.\d+)?|\.\d+)', text)
    if match is None:
        return None
    sign = '-' if match[1] or match[2] else ''
    return sign + match[3].replace(',', '')


def read_rows(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_model(adapter='none', training=False):
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32 if training else torch.float16, device_map={'': 0}
    )
    if adapter != 'none':
        model = PeftModel.from_pretrained(model, str(adapter))
    return model


def prompt(tokenizer, row):
    messages = [
        {'role': 'system', 'content': instruction},
        {'role': 'user', 'content': row['question']}
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.inference_mode()
def generate(model, tokenizer, prompts, k=1):
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                       return_token_type_ids=False, return_tensors='pt').to('cuda')
    options = dict(do_sample=False, num_beams=1)
    if k > 1:
        options.update(do_sample=True, num_return_sequences=k, temperature=0.8, top_p=0.95, top_k=0)
    ids = model.generate(**inputs, **options, max_new_tokens=limit, use_cache=True,
                         pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def predict(rows, adapter, output, resume=False):
    output = Path(output)
    partial = output.with_suffix('.partial')
    source = output if output.exists() else partial
    done = []
    if resume and source.exists():
        with source.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):
                    break
                done.append(json.loads(line))
    assert [r['id'] for r in done] == [r['id'] for r in rows[:len(done)]]
    if len(done) == len(rows) and source == output and output.exists():
        return done

    tokenizer = get_tokenizer()
    model = get_model(adapter).eval()
    if done:
        tmp = partial.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            for row in done:
                print(json.dumps(row, ensure_ascii=False), file=f)
        tmp.replace(partial)
    with partial.open('a' if done else 'w', encoding='utf-8') as f:
        for i in tqdm(range(len(done), len(rows), 16)):
            batch = rows[i:i + 16]
            texts = generate(model, tokenizer, [prompt(tokenizer, row) for row in batch])
            for row, text in zip(batch, texts, strict=True):
                result = dict(id=row['id'], text=text, answer=extract_answer(text))
                print(json.dumps(result, ensure_ascii=False), file=f)
                done.append(result)
            f.flush()
    partial.replace(output)
    return done


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    predict(read_rows(args.input), args.adapter, args.output)
