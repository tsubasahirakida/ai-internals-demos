# 第11章 なぜ GPU か

第1章の手順で `models/gpt2/` を用意してから、リポジトリのルートで実行します。
`matmul.py` 以降は Apple Silicon の GPU（MPS）が要ります。

```bash
python gpu/count.py
python gpu/memory.py
python gpu/matmul.py
python gpu/gpt2_mps.py
python gpu/train_memory.py
```

見る所:

- `count.py`: 行列の掛け算1回に、掛け算と足し算が何回要るか
- `memory.py`: パラメータ数から重みの大きさを見積もる
- `matmul.py`: 小さい行列では CPU が速く、大きい行列では GPU が速くなる
- `gpt2_mps.py`: GPT-2 の推論を CPU と GPU で比べる
- `train_memory.py`: 学習は重みの約4倍のテンソルを GPU に置く

時間は、環境と裏で動いている処理で大きく変わります。
