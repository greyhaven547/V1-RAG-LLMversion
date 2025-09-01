"""Command-line interface."""
import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="RAG document Q&A.")
    parser.add_subparsers(dest="command", required=True)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    print(f"Got command: {args.command}")


if __name__ == "__main__":
    main()
