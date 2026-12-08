"""Load both knowledge collections and print ingestion/chunking statistics."""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.document_loader import load_documents
from src.rag.document_chunker import chunk_documents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fundassist-dir", default="data/raw",
        help="Path to the FundAssist Markdown documents",
    )
    parser.add_argument(
        "--assignment-dir", default="sample_docs",
        help="Path to the Secure Knowledge Assistant Markdown documents",
    )
    parser.add_argument("--chunk-size", type=int, default=1200)
    args = parser.parse_args()

    collections = {
        "fundassist": Path(args.fundassist_dir),
        "secure_knowledge": Path(args.assignment_dir),
    }

    for collection_name, directory in collections.items():
        documents = load_documents(directory)
        chunks = chunk_documents(documents, chunk_size=args.chunk_size)
        print(f"\n[{collection_name}]")
        print(f"Documents: {len(documents)} | Chunks: {len(chunks)}")
        for document in documents:
            print(
                f"- {document['document_id']} | team={document['team']} "
                f"| version={document['version']} | status={document['status']}"
            )
        for chunk in chunks[:2]:
            print(f"  Sample: {chunk['chunk_id']} -> {chunk['citation']}")


if __name__ == "__main__":
    main()
