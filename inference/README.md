# inference

第10章のデモです。llama.cpp の推論サーバー `llama-server` を起動し、HTTP で呼びます。

llama.cpp は別に入れます(macOS は `brew install llama.cpp`)。第9章の手順で GGUF を取得してから、リポジトリのルートで起動します。

```bash
llama-server -m models/smollm2/SmolLM2-135M-Instruct-Q4_K_M.gguf --port 8080 --device none -lv 4
```

別のターミナルで実行します。

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}], "temperature": 0}'
python inference/probs.py
python inference/probs.py 1.5
```

終わったら、サーバーのターミナルで Ctrl+C を押して止めます。

| ファイル | 見る所 |
| --- | --- |
| `probs.py` | 次のトークンの上位5個と確率。temperature を変えても確率の表は変わらず、選ばれるトークンが変わること |
