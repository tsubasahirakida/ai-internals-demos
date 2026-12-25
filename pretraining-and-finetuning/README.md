# pretraining-and-finetuning

第8章のデモです。GPT-2 に LoRA を付けて短く学習し、保存されるのが小さな別ファイルで、元の重みは変わらないことを確かめます。

先に、第6章(`training/README.md`)の手順で、GPT-2 のファイルと Tiny Shakespeare を取得してください。コマンドはすべてリポジトリのルートで実行します。

```bash
shasum -a 256 models/gpt2/model.safetensors
python pretraining-and-finetuning/lora_train.py
shasum -a 256 models/gpt2/model.safetensors
ls -lgo models/gpt2-lora
python pretraining-and-finetuning/inspect_adapter.py
python pretraining-and-finetuning/lora_merge.py
```

`lora_train.py` は CPU で1分前後です(Apple M1。ほかの処理の状況で変わります)。損失や生成される文章は、環境と版で変わります。`lora_merge.py` は約 500MB のファイルを `models/gpt2-lora-merged/` に書き出します。

| ファイル | 見る所 |
| --- | --- |
| `lora_train.py` | 学習するパラメータの割合、評価用の損失が下がること、生成の文体の変化 |
| `inspect_adapter.py` | アダプタの中身が `lora_A`、`lora_B` という小さなテンソルであること |
| `lora_merge.py` | 元の重みに足し込んで1つのファイルにすると、点数がほぼ同じになること |
