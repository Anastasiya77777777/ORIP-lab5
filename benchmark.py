import time
import httpx
import json

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:3b"

SCENARIOS = [
    {"name": "Короткий вопрос", "prompt": "Привет! Как дела?", "max_tokens": 50},
    {"name": "Средний вопрос", "prompt": "Что такое MLOps? Ответь кратко.", "max_tokens": 100},
    {"name": "Длинный вопрос", "prompt": "Расскажи подробно, что такое квантование LLM и зачем оно нужно.", "max_tokens": 300},
]

print(f"{'Сценарий':<25} {'TTFT (ms)':<12} {'Tokens/s':<12} {'Всего токенов':<15}")
print("-" * 70)

for sc in SCENARIOS:
    payload = {
        "model": MODEL,
        "prompt": sc["prompt"],
        "stream": True,
        "options": {"num_predict": sc["max_tokens"]},
    }

    start = time.time()
    ttft = None
    token_count = 0
    last_time = None

    with httpx.stream("POST", OLLAMA_URL, json=payload, timeout=120) as response:
        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("response"):
                if ttft is None:
                    ttft = (time.time() - start) * 1000
                    last_time = time.time()
                token_count += 1
            if data.get("done"):
                break

    total_time = time.time() - start
    if token_count > 0 and ttft is not None:
        generation_time = total_time - (ttft / 1000)
        tps = token_count / generation_time if generation_time > 0 else 0
    else:
        tps = 0

    print(f"{sc['name']:<25} {ttft if ttft else 0:<12.1f} {tps:<12.2f} {token_count:<15}")