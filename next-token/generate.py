import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

MODEL_DIR = "models/gpt2"
PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 20


def generate(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, do_sample: bool) -> None:
    ids = tokenizer(PROMPT, return_tensors="pt")["input_ids"]
    print(PROMPT, end="", flush=True)

    for _ in range(MAX_NEW_TOKENS):
        with torch.no_grad():
            scores = model(ids).logits[0, -1]  # 毎回、列の全体を渡して計算する

        if do_sample:
            top = torch.topk(scores, k=50)  # 上位50個だけを候補にする（top-k）
            probs = torch.softmax(top.values, dim=-1)
            next_id = top.indices[torch.multinomial(probs, num_samples=1)]  # 抽選
        else:
            next_id = scores.argmax().reshape(1)  # いちばん点数の高いもの

        if next_id.item() == tokenizer.eos_token_id:
            break
        print(tokenizer.decode(next_id), end="", flush=True)  # 1トークンずつ表示
        ids = torch.cat([ids, next_id.reshape(1, 1)], dim=1)  # 末尾に足す
    print()


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(第1章と同じ2行)
    for p in model.parameters():
        p.data = p.data.clone()

    for trial in [1, 2]:
        print(f"--- greedy {trial}回目")
        generate(model, tokenizer, do_sample=False)
    for seed in [1, 2, 3]:
        print(f"--- サンプリング（乱数の種 {seed}）")
        torch.manual_seed(seed)
        generate(model, tokenizer, do_sample=True)


if __name__ == "__main__":
    main()
