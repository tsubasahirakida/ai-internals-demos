from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/gpt2"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    # 重みをメモリに写し直す(確認した環境では、これがないと Bus error で落ちた)
    for p in model.parameters():
        p.data = p.data.clone()

    token_id = tokenizer("Hello")["input_ids"][0]
    table = model.transformer.wte.weight
    row = table[token_id]

    print("Hello のトークン ID:", token_id)
    print("表の形:", list(table.shape))
    print("取り出した行の形:", list(row.shape))
    print("先頭の8個:")
    for value in row[:8].tolist():
        print(f"  {value:.8f}")


if __name__ == "__main__":
    main()
