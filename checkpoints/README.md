# checkpoints

第7章のデモです。学習を途中で止めて再開し、チェックポイントのファイルを開きます。

先に、第6章(`training/README.md`)の手順で、GPT-2 のファイルと Tiny Shakespeare を取得してください。コマンドはすべてリポジトリのルートで実行します。

```bash
python checkpoints/train_with_checkpoint.py --stop-at 150
ls -lgo models/tiny/checkpoints/step-100
python checkpoints/train_with_checkpoint.py --resume models/tiny/checkpoints/step-100
unzip -l models/tiny/checkpoints/step-100/optimizer.pt
xxd -l 80 models/tiny/checkpoints/step-100/optimizer.pt
python checkpoints/pickle_demo.py
python checkpoints/trainer_demo.py
```

zip の中の `data.pkl` と `data/0` を見るには、次のコマンドを実行します。

```bash
unzip -o models/tiny/checkpoints/step-100/optimizer.pt optimizer/data.pkl optimizer/data/0 -d models/tiny/unzipped
python -m pickletools models/tiny/unzipped/optimizer/data.pkl
xxd models/tiny/unzipped/optimizer/data/0
```

| ファイル | 見る所 |
| --- | --- |
| `train_with_checkpoint.py` | 100 ステップごとの保存と、`--resume` での再開。`--weights-only` を付けると重みだけで再開する |
| `pickle_demo.py` | pickle は読み込むだけで関数を呼べること(呼ぶのは無害な `print`)。`torch.load` の既定はこれを拒否する |
| `trainer_demo.py` | Hugging Face の `Trainer` が `checkpoint-<ステップ数>/` に保存するファイル(`accelerate` が必要) |

`pickle_demo.py` のような読み込み方を、出所の分からないファイルに対して行わないでください。
