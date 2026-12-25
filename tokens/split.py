import tiktoken

TEXTS = ["こんにちは", "東京都", "機械学習", "私は猫が好きです", "I like cats"]
NAMES = ["gpt2", "o200k_base"]


def piece(data: bytes) -> str:
    # 1トークンのバイト列を文字に戻す。文字の途中で切れていれば16進で表示する
    try:
        return repr(data.decode("utf-8"))
    except UnicodeDecodeError:
        return "<" + data.hex(" ") + ">"


def main() -> None:
    encodings = [tiktoken.get_encoding(name) for name in NAMES]
    for text in TEXTS:
        print(f"{text!r}（{len(text)}文字、UTF-8 で {len(text.encode())} バイト）")
        for enc in encodings:
            ids = enc.encode(text)
            pieces = [piece(enc.decode_single_token_bytes(i)) for i in ids]
            print(f"  {enc.name}: {len(ids)} トークン")
            print(f"    ID: {ids}")
            print(f"    断片: {' '.join(pieces)}")


if __name__ == "__main__":
    main()
