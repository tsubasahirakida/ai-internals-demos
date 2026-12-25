import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

DATA = "models/tinyshakespeare/input.txt"
OUT = "models/tiny"
STEPS, BATCH, LENGTH = 300, 32, 64


def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # 文章のあちこちから、長さ LENGTH の区間を BATCH 個切り出す
    starts = torch.randint(len(data) - LENGTH - 1, (BATCH,)).tolist()
    x = torch.stack([data[i : i + LENGTH] for i in starts])
    y = torch.stack([data[i + 1 : i + LENGTH + 1] for i in starts])  # 1つ後ろにずらす
    return x, y


def generate(model: GPT2LMHeadModel, tokenizer: AutoTokenizer) -> str:
    model.eval()
    torch.manual_seed(1)
    ids = tokenizer("ROMEO:", return_tensors="pt")["input_ids"]
    out = model.generate(ids, max_new_tokens=30, do_sample=True, temperature=0.8,
                         pad_token_id=tokenizer.eos_token_id)
    model.train()
    return tokenizer.decode(out[0])


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained("models/gpt2")
    with open(DATA, encoding="utf-8") as f:
        # verbose=False は「GPT-2 に一度に入る長さを超えている」という警告を消す指定
        data = torch.tensor(tokenizer(f.read(), verbose=False)["input_ids"])
    print(f"データ: {len(data):,} トークン")

    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_head=2, n_embd=64, n_positions=64)
    model = GPT2LMHeadModel(config)  # 重みは乱数
    print(f"パラメータ数: {model.num_parameters():,}")

    x, y = get_batch(data)
    print("入力の先頭:", x[0, :6].tolist(), repr(tokenizer.decode(x[0, :6])))
    print("正解の先頭:", y[0, :6].tolist(), repr(tokenizer.decode(y[0, :6])))

    print("\n学習前の生成:", repr(generate(model, tokenizer)))
    model.save_pretrained(f"{OUT}/step0")

    torch.manual_seed(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    start = time.time()
    for step in range(STEPS + 1):
        x, y = get_batch(data)
        logits = model(x).logits                                  # ① 予測する
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())  # ② 損失
        if step % 50 == 0:
            print(f"step {step:3}  損失 {loss.item():.4f}")
        if step == STEPS:
            break
        optimizer.zero_grad()   # 前の回の勾配を消す
        loss.backward()         # ③ 全部の重みの勾配を求める
        optimizer.step()        # ④ 全部の重みを少し動かす
    print(f"学習にかかった時間: {time.time() - start:.0f} 秒")

    print("\n学習後の生成:", repr(generate(model, tokenizer)))
    model.save_pretrained(f"{OUT}/step300")


if __name__ == "__main__":
    main()
