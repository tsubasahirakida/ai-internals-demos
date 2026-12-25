# training

第6章のデモです。学習の4つの手順を、重み1個の例と小さな言語モデルで確かめます。

先に、リポジトリのルートで GPT-2 のファイル(`sh overview/download.sh`。トークナイザーだけ使います)と、学習データの Tiny Shakespeare(約 1.1MB)を取得します。コマンドはすべてルートで実行します。

```bash
curl -fL --create-dirs -o models/tinyshakespeare/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python training/one_weight.py
python training/train.py
ls -lgo models/tiny/step0 models/tiny/step300
python training/compare.py
```

`train.py` は CPU で数分かかります(Apple M1 で2分前後。ほかの処理の状況で変わります)。損失や生成される文章は、環境と版で変わります。

| ファイル | 見る所 |
| --- | --- |
| `one_weight.py` | `w` が 0 から 2 に近づき、損失が下がること |
| `train.py` | 損失が 10.8 付近から下がること、学習の前後で生成が変わること |
| `compare.py` | 学習の前後で、テンソルの名前と形は同じで、数値が違うこと(第5章の `inspect_safetensors.py` の関数を使う) |
