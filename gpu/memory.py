MODELS = [
    # 名前とパラメータ数（Hugging Face の safetensors の情報）
    ("GPT-2 small", 124_439_808),
    ("SmolLM2-135M", 134_515_008),
    ("Llama 3.1 8B", 8_030_261_248),
    ("Llama 3.1 70B", 70_553_706_496),
    ("Llama 3.1 405B", 405_853_388_800),
]
BYTES = [("fp32", 4), ("fp16", 2), ("4bit", 0.5)]  # 重み1個のバイト数


def size(num_bytes: float) -> str:
    # 1GB = 10億バイトとして表示する
    if num_bytes < 1e9:
        return f"{num_bytes / 1e6:.0f}MB"
    if num_bytes < 1e10:
        return f"{num_bytes / 1e9:.1f}GB"
    return f"{num_bytes / 1e9:.0f}GB"


def main() -> None:
    header = "".join(f"{name:>8}" for name, _ in BYTES)
    print(f"{'モデル':<12}{header}")
    for model, params in MODELS:
        row = "".join(f"{size(params * b):>8}" for _, b in BYTES)
        print(f"{model:<15}{row}")


if __name__ == "__main__":
    main()
