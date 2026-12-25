import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2"
REPEAT = 9


def measure(model: torch.nn.Module, ids: torch.Tensor) -> float:
    # 次のトークンの点数を出す計算1回の時間（秒）の中央値
    times = []
    for _ in range(REPEAT + 1):
        start = time.perf_counter()
        with torch.no_grad():
            model(ids)
        if ids.device.type == "mps":
            torch.mps.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(確認した環境では、これがないと Bus error で落ちた)
    for p in model.parameters():
        p.data = p.data.clone()

    short = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]
    long = short.repeat(1, 100)  # 同じ5トークンを100回並べて500トークンにする

    for device in ["cpu", "mps"]:
        model.to(device)
        for ids in [short, long]:
            seconds = measure(model, ids.to(device))
            print(f"{device:>4} {ids.shape[1]:>4}トークン: {seconds * 1000:.1f}ms")


if __name__ == "__main__":
    main()
