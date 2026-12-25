import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "models/gpt2"
OUT = "models/gpt2-lora"
DATA = "models/tinyshakespeare/input.txt"
STEPS, BATCH, LENGTH = 100, 4, 64


def get_batch(data: torch.Tensor) -> torch.Tensor:
    starts = torch.randint(len(data) - LENGTH, (BATCH,)).tolist()
    return torch.stack([data[i : i + LENGTH] for i in starts])


def generate(model: torch.nn.Module, tokenizer: AutoTokenizer) -> str:
    model.eval()
    torch.manual_seed(1)
    ids = tokenizer("ROMEO:", return_tensors="pt")["input_ids"]
    out = model.generate(input_ids=ids, max_new_tokens=40, do_sample=True,
                         temperature=0.8, pad_token_id=tokenizer.eos_token_id)
    model.train()
    return tokenizer.decode(out[0])


def evaluate(model: torch.nn.Module, batches: list[torch.Tensor]) -> float:
    # 学習には使わないと決めた区間で、損失の平均を測る
    model.eval()
    with torch.no_grad():
        losses = [model(input_ids=x, labels=x).loss.item() for x in batches]
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    with open(DATA, encoding="utf-8") as f:
        data = torch.tensor(tokenizer(f.read(), verbose=False)["input_ids"])
    train_data, eval_data = data[:-10000], data[-10000:]  # 末尾は評価用に残す

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(BASE)
    for p in model.parameters():  # 第1章と同じ2行
        p.data = p.data.clone()
    print("学習前の生成:", repr(generate(model, tokenizer)))

    # c_attn(注意機構の行列)の横に、階数8の小さな行列を足す
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"],
                        fan_in_fan_out=True, task_type="CAUSAL_LM")
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    torch.manual_seed(0)
    batches = [get_batch(eval_data) for _ in range(8)]
    print(f"評価用の損失(学習前): {evaluate(model, batches):.4f}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-3)
    model.train()
    start = time.time()
    for step in range(1, STEPS + 1):
        x = get_batch(train_data)
        loss = model(input_ids=x, labels=x).loss  # ずらす処理は中で行われる
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"step {step:3}  損失 {loss.item():.4f}")
    print(f"学習にかかった時間: {time.time() - start:.0f} 秒")

    print(f"評価用の損失(学習後): {evaluate(model, batches):.4f}")
    print("学習後の生成:", repr(generate(model, tokenizer)))
    model.save_pretrained(OUT)


if __name__ == "__main__":
    main()
