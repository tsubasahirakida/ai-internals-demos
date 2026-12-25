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
        logits = model(ids).logits  # 形は [1, トークン数, 語彙の件数]

    scores = logits[0, -1]  # 最後の位置の点数 = 次のトークンの点数
    probs = torch.softmax(scores, dim=-1)  # 合計が1の確率に直す
    top = torch.topk(probs, k=10)

    print("logits の形:", list(logits.shape))
    print(f"{'順位':<3}{'トークン':<14}{'ID':>6}{'点数':>9}{'確率':>8}")
    for rank, (p, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
        token = repr(tokenizer.decode([i]))
        print(f"{rank:<5}{token:<16}{i:>6}{scores[i].item():>10.2f}{p:>9.2%}")
    print(f"上位10個の確率の合計: {top.values.sum().item():.2%}")
    print(f"全 {len(probs)} 個の確率の合計: {probs.sum().item():.6f}")


if __name__ == "__main__":
    main()
