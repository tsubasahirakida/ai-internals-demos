import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

DATA = "models/tinyshakespeare/input.txt"
OUT = "models/tiny/checkpoints"
STEPS, BATCH, LENGTH, SAVE_EVERY = 300, 32, 64, 100


def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # 第6章の train.py と同じ
    starts = torch.randint(len(data) - LENGTH - 1, (BATCH,)).tolist()
    x = torch.stack([data[i : i + LENGTH] for i in starts])
    y = torch.stack([data[i + 1 : i + LENGTH + 1] for i in starts])
    return x, y


def save(step: int, model: GPT2LMHeadModel, optimizer: torch.optim.Optimizer) -> None:
    path = f"{OUT}/step-{step}"
    model.save_pretrained(path)  # 重みと設定
    torch.save(optimizer.state_dict(), f"{path}/optimizer.pt")  # オプティマイザの状態
    torch.save(torch.get_rng_state(), f"{path}/rng_state.pth")  # 乱数の状態
    with open(f"{path}/state.json", "w") as f:
        json.dump({"step": step}, f)  # 何ステップ目か
    print(f"保存: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-at", type=int, default=STEPS)
    parser.add_argument("--resume", help="再開するチェックポイントのフォルダ")
    parser.add_argument("--skip-optimizer", action="store_true",
                        help="再開のとき optimizer.pt を読まない")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("models/gpt2")
    with open(DATA, encoding="utf-8") as f:
        data = torch.tensor(tokenizer(f.read(), verbose=False)["input_ids"])

    torch.manual_seed(0)
    if args.resume:
        model = GPT2LMHeadModel.from_pretrained(args.resume)
        for p in model.parameters():  # 第1章と同じ2行
            p.data = p.data.clone()
    else:
        config = GPT2Config(n_layer=2, n_head=2, n_embd=64, n_positions=64)
        model = GPT2LMHeadModel(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    start = 0
    torch.manual_seed(0)
    if args.resume:
        with open(os.path.join(args.resume, "state.json")) as f:
            start = json.load(f)["step"]
        torch.set_rng_state(torch.load(os.path.join(args.resume, "rng_state.pth")))
        if not args.skip_optimizer:
            optimizer.load_state_dict(torch.load(os.path.join(args.resume, "optimizer.pt")))
        print(f"step {start} から再開")

    for step in range(start, STEPS + 1):
        if step > start and step % SAVE_EVERY == 0:
            save(step, model, optimizer)
        x, y = get_batch(data)
        logits = model(x).logits
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        if step % 50 == 0:
            print(f"step {step:3}  損失 {loss.item():.4f}")
        if step in (args.stop_at, STEPS):
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    main()
