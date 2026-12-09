"""Export visible research messages from one explicitly selected Codex rollout."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    messages = []
    excluded = 0
    metadata = None
    injected = ("environment_context", "external_ide_context", "external_codex_apps_")
    with args.rollout.open(encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["type"] == "session_meta":
                metadata = row["payload"]["id"]
            if row["type"] != "response_item":
                continue
            item = row["payload"]
            role = item.get("role")
            if item["type"] != "message" or role not in ("user", "assistant"):
                continue
            parts = item["content"]
            if any(part["type"] not in ("input_text", "output_text") for part in parts):
                raise ValueError("A visible message contains a non-text attachment")
            body = "".join(part["text"] for part in parts)
            if role == "user" and body.lstrip().startswith(tuple("<" + kind for kind in injected)):
                excluded += 1
                continue
            messages.append(dict(timestamp=row["timestamp"], role=role,
                                 phase=item.get("phase"), content=body))
    assert metadata and messages
    # Fail before publication if standard credential formats appear in the visible transcript.
    patterns = r"(?i)sk-[a-z0-9_-]{25,}|ghp_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|-----BEGIN .*PRIVATE KEY-----|hf_[a-z0-9]{25,}"
    if any(re.search(patterns, m["content"]) for m in messages):
        raise ValueError("A transcript message matched a credential pattern")
    archive = dict(thread_id=metadata, message_count=len(messages), excluded_ui_messages=excluded,
                   last_message_at=messages[-1]["timestamp"], messages=messages)
    args.output.write_text(json.dumps(archive, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
