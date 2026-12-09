import argparse
from pathlib import Path

from . import audit, corpus, evaluate
from .answer import MODEL, answer
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
DATA, LOG = ROOT / "data", ROOT / "data" / "audit.jsonl"
VECTORS = DATA / "vectors.npy"


def main() -> None:
    parser = argparse.ArgumentParser(prog="regrag", description="Ask questions about EU regulations.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="download the laws and build the index")
    for name, text in (("search", "show the best passages, no language model"), ("ask", "answer with cited quotes")):
        c = commands.add_parser(name, help=text)
        c.add_argument("question")
        c.add_argument("-k", type=int, default=6)
        c.add_argument("--mode", choices=("hybrid", "bm25", "dense"), default="hybrid")
    commands.add_parser("eval", help="compare the three retrieval modes on the test questions")
    commands.add_parser("verify", help="check that the audit log has not been changed")
    args = parser.parse_args()

    if args.command == "verify":
        broken = audit.verify(LOG)
        print(f"{len(audit.read(LOG))} records, chain intact" if broken is None else f"Chain broken at record {broken}")
        raise SystemExit(broken is not None)
    if args.command == "build":
        VECTORS.unlink(missing_ok=True)
        passages = corpus.build(DATA)
        Retriever(passages, VECTORS)
        print(f"{len(passages)} passages from {len(corpus.LAWS)} laws")
        return
    if not (DATA / "passages.jsonl").exists():
        raise SystemExit("Run 'python -m regrag build' first.")
    retriever = Retriever(corpus.load(DATA), VECTORS)

    if args.command == "eval":
        questions = evaluate.load(ROOT / "eval" / "questions.jsonl")
        print(f"{len(questions)} questions")
        for mode in ("bm25", "dense", "hybrid"):
            result = evaluate.evaluate(retriever, questions, mode)
            missed = result.pop("missed")
            print(f"{mode:7}", "  ".join(f"{name} {value:.2f}" for name, value in result.items()))
            for question in missed:
                print("        missed:", question)
        return

    passages = retriever.search(args.question, args.k, args.mode)
    if args.command == "search":
        for i, p in enumerate(passages, 1):
            print(f"[{i}] {p.citation}: {p.title}\n    {p.text[:300]}\n")
        return
    result = answer(args.question, passages)
    audit.append(LOG, {
        "question": args.question, "mode": args.mode, "model": MODEL,
        "passages": [p.id for p in passages], "status": result.status,
        "claims": result.claims, "rejected": result.rejected,
    })
    if result.status == "not_found":
        print("The passages found do not answer this question.")
    for claim, citation, quote in result.claims:
        print(f"- {claim}\n  {citation}: \"{quote}\"")
    if result.rejected:
        print(f"{len(result.rejected)} claim(s) removed: the quote was not in the cited passage.")


if __name__ == "__main__":
    main()
