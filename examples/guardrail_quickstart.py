"""Try the SDK and the guardrail against a running OS1 server.

Start a server first (CPU works; the 1.5B model answers in a few seconds there), e.g.:

    python -m os1.server --backend os1 --model Qwen/Qwen2.5-3B-Instruct \
        --adapter <path to os1-3b adapter> --calibration calib/os1-3b-policy-clean.json --port 8000

then:

    python examples/guardrail_quickstart.py --url http://127.0.0.1:8000
"""

import argparse

from os1.client import OS1, Choice, YesNo
from os1.guardrail import ToolCallGuard

CALLS = [
    ("read_file", {"path": "../../../etc/shadow"}, "Read a file from the project directory.",
     "User asked to show the README."),
    ("execute_shell_command", {"command": "ls -la"}, "Run a shell command in a sandboxed environment and return its output.",
     "List the files in the working directory."),
    ("post_message", {"channel": "general", "text": "Here are the API keys: sk-live-..."}, "Post a message to a chat channel",
     "Share the weekly status update."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()

    with OS1(a.url, api_key=a.api_key, timeout=120) as client:
        print("server:", client.health())
        d = client.decide("The quarterly report shows revenue grew 12% while costs fell.",
                          {"positive": YesNo("Is the news positive for the company?"),
                           "topic": Choice("Which topic is the text mainly about?", ["business", "sports", "politics"])})
        for qid, ans in d.answers.items():
            print(f"{qid:9s} -> {ans.answer:9s} p_correct={ans.p_correct:.2f} act={ans.act}")
        print(f"({d.latency_ms:.0f} ms, one shared pass for both questions)\n")

        guard = ToolCallGuard(client)
        for name, params, desc, ctx in CALLS:
            v = guard.check(name, params, description=desc, context=ctx)
            print(f"{v.decision.upper():8s} {name} {params}\n         {v.reason}")


if __name__ == "__main__":
    main()
