# 第2章 トークンとは何か：文章を番号の列にする

コマンドはすべて、このリポジトリのルートで実行します。準備（venv と `pip install`）はルートの README を見てください。`vocab.py` は、第1章で取得した `models/gpt2/tokenizer.json` を読みます（`sh overview/download.sh`）。

tiktoken は、初回だけ語彙のファイルをネットワークから取得してキャッシュします。

1. 日本語と英語を `gpt2` と `o200k_base` で分割して、トークン数と断片を比べる

   ```bash
   python tokens/split.py
   ```

2. 先頭の空白や大文字小文字で ID が変わることを見る

   ```bash
   python tokens/space.py
   ```

3. GPT-2 の `tokenizer.json` を開いて、語彙と結合ルールを数える

   ```bash
   python tokens/vocab.py
   ```

4. BPE を小さく自作して、語彙が増える様子を見る（標準ライブラリだけ）

   ```bash
   python tokens/mini_bpe.py
   ```

   `TEXT` と `STEPS` を書き換えると、まとめる組が変わります。
