import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_id = 'Qwen/Qwen3.5-0.8B'
instruction = (
    'Return only a JSON array of function calls, each of the form '
    '{"name":"function_name","arguments":{"parameter":"value"}}. '
    'Use only the listed functions and their parameters. Preserve JSON value types. '
    'Include all requested calls. If no function fits the request, return [].'
)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def prompt(tokenizer, row, examples=()):
    messages = [{'role': 'system', 'content': instruction}]
    for item in examples:
        question = 'Tools: ' + compact(item['tools']) + '\nRequest: ' + item['query']
        messages.append({'role': 'user', 'content': question})
        messages.append({'role': 'assistant', 'content': compact(item['answers'])})
    question = 'Tools: ' + compact(row['tools']) + '\nRequest: ' + row['query']
    messages.append({'role': 'user', 'content': question})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_model(quantized=False, training=False):
    kwargs = {}
    if quantized:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16
        )
    dtype = torch.float32 if training and not quantized else torch.float16
    return AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map={'': 0}, **kwargs
    )


def parse(text):
    try:
        calls = json.loads(text)
    except ValueError:
        return None
    if not isinstance(calls, list):
        return None
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get('name'), str):
            return None
        if not isinstance(call.get('arguments'), dict):
            return None
    return calls


@torch.inference_mode()
def generate(model, tokenizer, rows, examples=(), batch_size=8):
    model.eval()
    texts = [prompt(tokenizer, row, examples) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    answers = [None] * len(rows)
    for start in tqdm(range(0, len(rows), batch_size)):
        indices = order[start:start + batch_size]
        inputs = tokenizer([texts[i] for i in indices], padding=True, add_special_tokens=False,
                           return_tensors='pt', return_token_type_ids=False).to('cuda')
        ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, num_beams=1,
                             pad_token_id=tokenizer.pad_token_id, use_cache=True)
        outputs = tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for i, output in zip(indices, outputs):
            answers[i] = {'id': rows[i]['id'], 'calls': parse(output.strip())}
    return answers


def predict(rows, adapter='none', examples=()):
    quantized = False
    if adapter != 'none':
        config = Path(adapter) / 'inference.json'
        if config.exists():
            quantized = json.loads(config.read_text())['quantized']
    model = get_model(quantized)
    if adapter != 'none':
        model = PeftModel.from_pretrained(model, str(adapter))
    return generate(model, get_tokenizer(), rows, examples)


def write_answers(path, answers):
    path = Path(path)
    tmp = path.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for answer in answers:
            print(json.dumps(answer, ensure_ascii=False), file=f)
    tmp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    with open(args.input, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    write_answers(args.output, predict(rows, args.adapter))
