# inside-the-model

第4章のデモです。GPT-2 small の中の計算を、テンソルの形と順番で確かめます。

先に、リポジトリのルートで準備(ルートの README)と、モデルの取得(`sh overview/download.sh`)を済ませてください。コマンドはすべてルートで実行します。

```bash
python inside-the-model/shapes.py
python inside-the-model/embedding.py
python inside-the-model/steps.py
```

| ファイル | 見る所 |
| --- | --- |
| `shapes.py` | テンソルの名前と形。合計が 124,439,808 になること |
| `embedding.py` | `Hello`(ID 15496)がモデルの中で 768 個の数値になること。第5章でファイルから同じ値を読みます |
| `steps.py` | 埋め込み、12 層、点数の順に手で呼んだ結果が `model(ids)` と一致すること |
