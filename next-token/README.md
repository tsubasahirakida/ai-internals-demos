# 第3章 次のトークンを選ぶ：確率、temperature、繰り返し

コマンドはすべて、このリポジトリのルートで実行します。準備（venv と `pip install`）はルートの README を見てください。`models/gpt2/` は第1章で取得します（`sh overview/download.sh`）。

1. 次のトークンの確率の上位10個を、点数（logits）と並べて見る

   ```bash
   python next-token/top10.py
   ```

2. temperature を 0.5、1.0、1.5 に変えて、確率の偏りを比べる

   ```bash
   python next-token/temperature.py
   ```

3. 自分で書いたループで 20 トークン生成する。greedy は2回とも同じ、サンプリングは乱数の種で変わります

   ```bash
   python next-token/generate.py
   ```

`PROMPT` を書き換えると、別の文の続きを試せます。値は環境やライブラリの版で変わることがあります。
