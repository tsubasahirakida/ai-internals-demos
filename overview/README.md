# 第1章 AI の地図：モデルは3種類のファイルでできている

コマンドはすべて、このリポジトリのルートで実行します。準備（venv と `pip install`）はルートの README を見てください。

1. GPT-2 small のファイルを `models/gpt2/` に取得する（約 550MB）

   ```bash
   sh overview/download.sh
   ```

2. ファイルを一覧する。`model.safetensors` が全体の大部分を占めます

   ```bash
   ls -lgo models/gpt2
   cat models/gpt2/config.json
   xxd -l 96 models/gpt2/model.safetensors
   ```

3. 読み込んで、英語の文の続きを10トークン生成する

   ```bash
   python overview/hello.py
   ```

   `do_sample=False` なので、毎回同じ続きになります。
