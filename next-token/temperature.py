import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2"
PROMPT = "The capital of France is"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(第1章と同じ2行)
    for p in model.parameters():
        p.data = p.data.clone()

    ids = tokenizer(PROMPT, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        scores = model(ids).logits[0, -1]

    for temperature in [0.5, 1.0, 1.5]:
        # 点数を temperature で割ってから確率に直す
        probs = torch.softmax(scores / temperature, dim=-1)
        top = torch.topk(probs, k=5)
        print(f"temperature = {temperature}")
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            bar = "█" * round(p * 100)
            print(f"  {tokenizer.decode([i])!r:12}{p:>7.2%} {bar}")

        # 確率の大きい順に足して、90% に届くまでの個数
        cumulative = torch.sort(probs, descending=True).values.cumsum(dim=0)
        needed = int((cumulative < 0.9).sum()) + 1
        print(f"  確率の合計が 90% に届くのに必要な個数: {needed}")


if __name__ == "__main__":
    main()
