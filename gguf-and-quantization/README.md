# gguf-and-quantization

第9章のデモです。GGUF ファイルを、Python の標準ライブラリだけで読みます(PyTorch は不要です)。

コマンドはすべてリポジトリのルートで実行します。まずモデルを取得します(約 105MB)。第三者(bartowski 氏)が変換して公開しているファイルです。

```bash
curl -L --create-dirs -o models/smollm2/SmolLM2-135M-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
xxd -l 64 models/smollm2/SmolLM2-135M-Instruct-Q4_K_M.gguf
python gguf-and-quantization/inspect_gguf.py
python gguf-and-quantization/read_q8.py
```

| ファイル | 見る所 |
| --- | --- |
| `inspect_gguf.py` | メタデータ、テンソルの目次、型ごとの個数と大きさ、ファイルサイズの検算 |
| `read_q8.py` | Q8_0 の1ブロックを数値に戻し、量子化前の値と比べる(元のファイルの一部を HTTP で取得するのでネットワークが必要) |

本文の図の元ファイルは `figures/gguf-and-quantization-layout.html` です。
