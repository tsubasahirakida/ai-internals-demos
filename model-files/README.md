# model-files

第5章のデモです。`model.safetensors` を、Python の標準ライブラリだけで読みます(PyTorch は不要です)。

先に、リポジトリのルートでモデルを取得してください(`sh overview/download.sh`)。コマンドはすべてルートで実行します。

```bash
xxd -l 80 models/gpt2/model.safetensors
python model-files/inspect_safetensors.py
python model-files/read_values.py
python model-files/count_params.py
```

| ファイル | 見る所 |
| --- | --- |
| `inspect_safetensors.py` | ヘッダーの長さ、テンソルの一覧、ファイルサイズの検算 |
| `read_values.py` | `Hello` の行の位置を計算して読むと、第4章の `inside-the-model/embedding.py` と同じ値になること |
| `count_params.py` | 全要素数からマスクを引くと 124,439,808 になること |

本文の図の元ファイルは `figures/model-files-layout.html` です。
