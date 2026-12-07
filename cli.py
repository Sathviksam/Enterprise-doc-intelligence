"""Command line: python cli.py <command>

  ingest             read data/, chunk, embed, save the index
  ask "question"     answer one question with citations
  chat               ask many questions in a row (follow-up questions work)
  eval               compare retrieval modes on eval/questions.json (or --file other.json)
  models             list Gemini models your API key can use
  feedback-export    turn web-app thumbs up/down into eval/feedback_questions.json
  cleanup            delete web workspaces unused for WORKSPACE_TTL_DAYS days
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from docintel.config import ROOT, Settings
from docintel.evaluate import evaluate, format_table, load_questions
from docintel.feedback import export_feedback
from docintel.generation import GenerationError
from docintel.pipeline import ALL_MODES, DocIntel
from docintel.store import IndexNotFoundError


def print_answer(answer, show_scores: bool, all_sources: bool = False) -> None:
    if answer.standalone_question and answer.standalone_question != answer.question:
        print(f"\n(Searched for: {answer.standalone_question})")
    print("\n" + answer.text)
    if answer.warnings:
        print()
        for warning in answer.warnings:
            print(f"WARNING: {warning}")

    cited = [s for s in answer.sources if s["n"] in answer.cited]
    if all_sources or not cited:
        shown = answer.sources
        print("\nChunks retrieved (* = cited in the answer):")
    else:
        shown = cited
        print("\nSources cited in the answer:")
    for s in shown:
        mark = "*" if s["n"] in answer.cited else " "
        place = f", {s['location']}" if s["location"] else ""
        score = f"  score={s['score']:.2f}" if show_scores and s["score"] is not None else ""
        body = s["text"].split("\n", 1)[1] if s["text"].startswith("[") and "\n" in s["text"] else s["text"]
        snippet = " ".join(body.split())[:90]
        print(f" {mark}[{s['n']}] {s['source']}{place}{score}\n      {snippet}...")


def cmd_models() -> None:
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("Put GOOGLE_API_KEY=... in the .env file first.")
    from google import genai

    client = genai.Client(api_key=key)
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if "gemini" in model.name and (not actions or "generateContent" in actions):
            print(model.name.removeprefix("models/"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise Document Intelligence")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--show-scores", action="store_true", help="print reranker scores")
    ask.add_argument("--all-sources", action="store_true", help="also list chunks the answer did not cite")
    chat = sub.add_parser("chat")
    chat.add_argument("--show-scores", action="store_true")
    chat.add_argument("--all-sources", action="store_true")
    evaluation = sub.add_parser("eval")
    evaluation.add_argument("--file", default=str(ROOT / "eval" / "questions.json"),
                            help="questions file (default: eval/questions.json)")
    sub.add_parser("models")
    sub.add_parser("feedback-export")
    sub.add_parser("cleanup")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    # Windows consoles often use a legacy encoding that cannot print symbols such as the rupee sign.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = Settings()
    if args.command == "models":
        cmd_models()
        return
    if args.command == "feedback-export":
        counts = export_feedback(settings.workspaces_dir, ROOT / "eval")
        print(f"{counts['records']} feedback records: {counts['thumbs_up_exported']} thumbs-up questions "
              f"saved to eval/feedback_questions.json, {counts['thumbs_down']} thumbs-down saved to "
              f"eval/feedback_to_review.json")
        return
    if args.command == "cleanup":
        from docintel.workspace import WorkspaceManager

        removed = WorkspaceManager(settings).cleanup_old()
        print(f"Removed {len(removed)} workspace(s) unused for {settings.workspace_ttl_days}+ days.")
        return

    app = DocIntel(settings)
    try:
        if args.command == "ingest":
            stats = app.ingest()
            print(f"Indexed {stats['files']} files, {stats['pages_or_documents']} pages/documents, "
                  f"{stats['chunks']} chunks.")
        elif args.command == "ask":
            print_answer(app.ask(args.question), args.show_scores, args.all_sources)
        elif args.command == "chat":
            print("Ask a question (empty line to quit). Follow-up questions are understood.")
            history: list[dict] = []
            while True:
                question = input("\n> ").strip()
                if not question:
                    break
                answer = app.ask(question, history)
                print_answer(answer, args.show_scores, args.all_sources)
                history += [{"role": "user", "content": question},
                            {"role": "assistant", "content": answer.text}]
                history = history[-6:]
        elif args.command == "eval":
            path = Path(args.file)
            questions = load_questions(path)
            if not questions:
                sys.exit(f"No questions in {path}")
            print(format_table(evaluate(app, questions)))
            print(f"\n{len(questions)} questions from {path.name}. Modes: {', '.join(ALL_MODES)}")
    except (IndexNotFoundError, GenerationError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
