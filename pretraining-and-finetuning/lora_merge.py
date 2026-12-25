import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "models/gpt2"
ADAPTER = "models/gpt2-lora"
OUT = "models/gpt2-lora-merged"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE)
    for p in model.parameters():  # 第1章と同じ2行
        p.data = p.data.clone()

    model = PeftModel.from_pretrained(model, ADAPTER)  # 元の重み + アダプタ
    model.eval()
    ids = tokenizer("ROMEO:", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        before = model(input_ids=ids).logits

    merged = model.merge_and_unload()  # アダプタの分を元の行列に足し込む
    with torch.no_grad():
        after = merged(input_ids=ids).logits
    print("点数の差の最大:", f"{(before - after).abs().max().item():.6f}")

    merged.save_pretrained(OUT)
    for path in [f"{BASE}/model.safetensors", f"{ADAPTER}/adapter_model.safetensors",
                 f"{OUT}/model.safetensors"]:
        print(f"{os.path.getsize(path):>12,}  {path}")


if __name__ == "__main__":
    main()
