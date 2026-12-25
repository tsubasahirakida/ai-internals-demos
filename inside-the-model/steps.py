import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(確認した環境では、これがないと Bus error で落ちた)
    for p in model.parameters():
        p.data = p.data.clone()

    ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]
    gpt2 = model.transformer

    with torch.no_grad():
        print("入力:", list(ids.shape), ids[0].tolist())

        # ① 埋め込み: トークンの表と位置の表から行を取り出して足す
        positions = torch.arange(ids.shape[1])
        x = gpt2.wte(ids) + gpt2.wpe(positions)
        print("① 埋め込み:", list(x.shape))

        # ② 同じ形の層を順に通す
        for i, block in enumerate(gpt2.h):
            x = block(x)
            print(f"② 層 {i:2d} の出力:", list(x.shape))
        x = gpt2.ln_f(x)

        # ③ 語彙への点数
        logits = model.lm_head(x)
        print("③ 点数:", list(logits.shape))

        expected = model(ids).logits

    print("model(ids) と一致:", torch.allclose(logits, expected))
    best = int(logits[0, -1].argmax())
    print("点数が最大のトークン:", best, repr(tokenizer.decode([best])))


if __name__ == "__main__":
    main()
