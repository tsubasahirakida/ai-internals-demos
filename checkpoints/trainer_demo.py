import os

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

OUT = "models/tiny/trainer"


def main() -> None:
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=64, n_positions=64))
    # 中身は何でもよいので、乱数のトークン ID を学習データにする
    rows = [torch.randint(50257, (64,)) for _ in range(32)]
    dataset = [{"input_ids": row, "labels": row} for row in rows]

    args = TrainingArguments(
        output_dir=OUT,
        max_steps=4,
        save_steps=2,  # 2ステップごとにチェックポイントを保存
        per_device_train_batch_size=8,
        use_cpu=True,
        report_to="none",
    )
    Trainer(model=model, args=args, train_dataset=dataset).train()

    for name in sorted(os.listdir(OUT)):
        print(name)
    last = f"{OUT}/checkpoint-4"
    print(f"--- {last}")
    for name in sorted(os.listdir(last)):
        print(f"{os.path.getsize(f'{last}/{name}'):>12,}  {name}")


if __name__ == "__main__":
    main()
