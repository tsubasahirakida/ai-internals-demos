import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2"


def show(label: str) -> None:
    # GPU に置いているテンソルの合計
    torch.mps.synchronize()
    used = torch.mps.current_allocated_memory()
    print(f"{used / 1e6:>6,.0f}MB  {label}")


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(確認した環境では、これがないと Bus error で落ちた)
    for p in model.parameters():
        p.data = p.data.clone()

    model.to("mps")
    show("重みを載せた（推論で常に置く分）")

    ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]
    ids = ids.to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    loss = model(ids, labels=ids).loss
    loss.backward()
    del loss
    show("勾配を求めた後（重み + 勾配）")

    optimizer.step()
    show("オプティマイザを1回動かした後（重み + 勾配 + Adam の状態）")


if __name__ == "__main__":
    main()
