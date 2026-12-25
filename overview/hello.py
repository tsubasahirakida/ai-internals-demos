from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)

    # 重みをファイルから参照したままにせず、メモリに写し直す
    # (Apple Silicon の Mac では、これがないと Bus error で落ちることがある)
    for p in model.parameters():
        p.data = p.data.clone()

    # 文章をトークン ID の列にする
    inputs = tokenizer("The capital of France is", return_tensors="pt")
    print("入力のトークン ID:", inputs["input_ids"][0].tolist())

    # 次のトークンを10個、毎回いちばん確率の高いものを選んで足していく
    output = model.generate(
        **inputs,
        max_new_tokens=10,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    print("出力のトークン ID:", output[0].tolist())
    print("文章:", tokenizer.decode(output[0]))


if __name__ == "__main__":
    main()
