import tiktoken

TEXTS = ["Hello", " Hello", "hello", " hello", "HELLO"]


def main() -> None:
    enc = tiktoken.get_encoding("gpt2")
    for text in TEXTS:
        print(f"{text!r:10} -> {enc.encode(text)}")


if __name__ == "__main__":
    main()
