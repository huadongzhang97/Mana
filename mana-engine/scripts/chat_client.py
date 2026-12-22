"""Text chat client for the persistent Mana Engine service; uses only Python's standard library."""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mana_engine.serving.chat import session, show


def completion(args, messages):
    body = dict(model="mana_engine-qwen", messages=messages, max_tokens=args.tokens, temperature=0, stream=False)
    headers = {"Content-Type": "application/json; charset=utf-8"}
    api_key = os.environ.get("MANA_ENGINE_API_KEY")
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = error.reason
        raise RuntimeError("HTTP %d: %s" % (error.code, detail)) from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError("service request failed: " + str(error)) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--system", default=None)
    parser.add_argument("--prompt", default=None, help="send one message and exit; otherwise run an interactive conversation")
    args = parser.parse_args()
    if args.tokens < 1 or args.timeout <= 0:
        parser.error("positive token and timeout limits required")
    try:
        session(lambda messages: completion(args, messages), args.system, args.prompt)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
