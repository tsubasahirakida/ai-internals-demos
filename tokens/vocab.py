import json

PATH = "models/gpt2/tokenizer.json"


def main() -> None:
    with open(PATH, encoding="utf-8") as f:
        data = json.load(f)

    model = data["model"]
    vocab = model["vocab"]  # 断片 -> ID の表
    merges = model["merges"]  # 結合のルール（優先順）

    print("トップのキー:", list(data.keys()))
    print("model のキー:", list(model.keys()))
    print("語彙の件数:", len(vocab))
    print("結合ルールの件数:", len(merges))
    print("結合ルールの先頭5件:", merges[:5])
    print("特別なトークン:", [(t["content"], t["id"]) for t in data["added_tokens"]])

    for token in ["Hello", "ĠHello", "Ġthe"]:
        print(f"語彙[{token!r}] = {vocab[token]}")


if __name__ == "__main__":
    main()
