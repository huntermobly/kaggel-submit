"""Run a sample or pass a question and notes file on the command line."""

import argparse
import json
from pathlib import Path

from .router import SmartRouterAgent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default="How long do I have to return an item?")
    parser.add_argument("--notes", type=Path, help="A UTF-8 file with one 'id: text' note per line.")
    args = parser.parse_args()
    notes = (
        args.notes.read_text(encoding="utf-8-sig")
        if args.notes
        else "returns: Unused items can be returned within 30 days.\n"
        "shipping: Orders ship within two business days."
    )
    response = SmartRouterAgent().run(notes=notes, text=args.question)
    print(json.dumps(response, indent=2, ensure_ascii=False))
    return int(response["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
