import json
import math
import sys
import urllib.request

URL = "http://127.0.0.1:8080/completion"
PROMPT = "The capital of France is"


def main() -> None:
    temperature = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    body = {"prompt": PROMPT, "n_predict": 1, "temperature": temperature, "n_probs": 5, "seed": 1}
    request = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        result = json.load(response)

    first = result["completion_probabilities"][0]
    print(f"temperature {temperature} で選ばれたトークン: {first['token']!r}")
    for item in first["top_logprobs"]:
        # logprob は確率の自然対数。exp で確率に戻す
        print(f"  {item['token']!r:12} id {item['id']:5}  {math.exp(item['logprob']):7.2%}")


if __name__ == "__main__":
    main()
