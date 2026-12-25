import json
import struct
import urllib.request

from inspect_gguf import PATH, read_gguf

ORIGINAL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors"


def fetch(start: int, length: int) -> bytes:
    # HTTP の Range ヘッダーで、ファイルの一部だけを取る
    request = urllib.request.Request(ORIGINAL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request) as response:
        assert response.status == 206, "Range が無視された"
        return response.read()


def main() -> None:
    meta, tensors, data_start = read_gguf(PATH)
    token_id = meta["tokenizer.ggml.tokens"].index("Hello")
    name, shape, kind, offset = tensors[0]
    assert name == "token_embd.weight" and kind == 8  # 8 = Q8_0

    # 1行 = 576個 = 18ブロック、1ブロック = 34バイト
    position = data_start + offset + token_id * (shape[0] // 32) * 34
    with open(PATH, "rb") as f:
        f.seek(position)
        block = f.read(34)
    (scale,) = struct.unpack("<e", block[:2])  # e は2バイトの浮動小数点数(fp16)
    integers = struct.unpack("<32b", block[2:])  # b は1バイトの整数(-128〜127)

    # 量子化する前の値を、元の safetensors から読む
    (length,) = struct.unpack("<Q", fetch(0, 8))
    info = json.loads(fetch(8, length))["model.embed_tokens.weight"]
    row_start = 8 + length + info["data_offsets"][0] + token_id * shape[0] * 2
    raw = fetch(row_start, 64)
    # BF16 は fp32 の上位16ビット。下に0を2バイト足すと fp32 として読める
    originals = [struct.unpack("<f", b"\x00\x00" + raw[i : i + 2])[0] for i in range(0, 64, 2)]

    print(f"Hello の ID: {token_id}  ブロックの位置: {position} (16進で {position:x})")
    print("元の型:", info["dtype"], info["shape"])
    print("目盛りの幅:", f"{scale:.8f}", f"(バイト {block[:2].hex(' ')})")
    print("\n  元の値     -> 整数 -> 戻した値      ずれ")
    for original, q in list(zip(originals, integers))[:8]:
        restored = scale * q
        print(f"  {original: .6f} -> {q:4d} -> {restored: .6f}  {restored - original: .6f}")
    errors = [abs(scale * q - x) for x, q in zip(originals, integers)]
    print(f"\n32個のずれの最大: {max(errors):.6f}（目盛りの幅の {max(errors) / scale:.2f} 倍）")


if __name__ == "__main__":
    main()
