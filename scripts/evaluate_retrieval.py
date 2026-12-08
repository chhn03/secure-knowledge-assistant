from src.embeddings.ollama_embeddings import OllamaEmbeddingService
from src.vectorstore.chroma_store import ChromaStore
from src.rag.knowledge_reranker import (
    KnowledgeReranker,
    detect_policy_intent
)
from src.rag.document_retrieval_service import KnowledgeRetrieval
from scripts.evaluation_dataset import evaluation_questions
from src.security.access_control import allowed_teams

from src.rag.answer_generator import AnswerGenerator
from src.agent.graph import build_knowledge_graph
from src.config import ABSTENTION_MESSAGE

embedding_service = OllamaEmbeddingService()
chroma_store = ChromaStore()
retrieval_service = KnowledgeRetrieval(embedding_service, chroma_store)
reranker = KnowledgeReranker()

answer_generator = AnswerGenerator()

knowledge_graph = build_knowledge_graph(
    retrieval_service=retrieval_service,
    knowledge_reranker=reranker,
    answer_generator=answer_generator
)

DEBUG = False

def inspect_results(results, expected):
    if any(is_relevant(item, expected) for item in results):
        return

    print("\nEXPECTED:")
    print("Document:", expected["expected_document"])
    print("Version:", expected["expected_version"])
    print("Content:", expected["expected_content"])

    print("\nACTUAL TOP RESULTS:")

    for rank, item in enumerate(results, start=1):
        metadata = item["metadata"]

        print(f"\nRank: {rank}")
        print("Document:", metadata.get("document_title"))
        print("Version:", metadata.get("version"))
        print("Team:", metadata.get("team"))
        print("Section:", metadata.get("section_path"))
        print("Content:", item["content"][:300])

def is_relevant(item, expected):
    if not expected["expected_answerable"]:
        return False

    metadata = item["metadata"]

    document_matches = (
        metadata.get("document_title")
        == expected["expected_document"]
    )

    version_matches = (
        metadata.get("version")
        == expected["expected_version"]
    )

    section_matches = (
        expected["expected_section"].lower()
        in (metadata.get("section_path") or "").lower()
    )

    content_matches = (
        expected["expected_content"].lower()
        in item["content"].lower()
    )

    return (
        document_matches
        and version_matches
        and section_matches
        and content_matches
    )

def normalize_vector_results(results):
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    normalized_results = []

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        normalized_results.append({
            "content": document,
            "metadata": metadata,
            "vector_distance": distance
        })

    return normalized_results

def calculate_mrr(results, expected):
    for rank, item in enumerate(results, start=1):
        if is_relevant(item, expected):
            return 1 / rank

    return 0.0

def calculate_precision_at_5(results, expected):
    top_results = results[:5]

    if not top_results:
        return 0.0

    relevant_count = sum(
        1 for item in top_results
        if is_relevant(item, expected)
    )

    return relevant_count / len(top_results)

def evaluate_question(expected):
    question = expected["question"]

    # Stage 1: Vector retrieval
    results = retrieval_service.retrieve(
        question=question,
        employee_team=expected["employee_team"],
        n_results=10
    )

    # Stage 2: Cross-Encoder reranking
    reranked_results = reranker.rerank(
        question=question,
        results=results,
        top_k=10
    )

    # Stage 3: Policy-aware ranking
    intent = detect_policy_intent(question)

    final_results = reranker.apply_policy_preference(
        reranked_results,
        intent
    )

    normalized_results = normalize_vector_results(results)

    return normalized_results, reranked_results, final_results

def inspect_reranker_scores():
    for expected in evaluation_questions:
        if expected["test_type"] not in ("retrieval", "abstention"):
            continue

        question = expected["question"]

        results = retrieval_service.retrieve(
            question=question,
            employee_team=expected["employee_team"],
            n_results=10
        )

        reranked_results = reranker.rerank(
            question=question,
            results=results,
            top_k=5
        )

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("ANSWERABLE:", expected["expected_answerable"])
        print("=" * 70)

        for rank, item in enumerate(reranked_results, start=1):
            metadata = item["metadata"]

            print(
                f"Rank {rank} | "
                f"Document: {metadata.get('document_title')} | "
                f"Score: {item['rerank_score']:.4f}"
            )

            print("Section:", metadata.get("section_path"))
            print("Version:", metadata.get("version"))
            print("Status:", metadata.get("status"))
            print("Content:", item["content"][:400])

def evaluate_access_control(expected):
    question = expected["question"]
    employee_team = expected["employee_team"]
    results = retrieval_service.retrieve(
        question=question,
        employee_team=employee_team,
        n_results=10
    )
    metadata_list = results["metadatas"][0]
    permitted_teams = allowed_teams(employee_team)

    is_authorized = bool(metadata_list) and all(
        metadata.get("team") in permitted_teams
        for metadata in metadata_list
    )

    return is_authorized

def evaluate_answer(expected):
    initial_state = {
        "question": expected["question"],
        "employee_team": expected["employee_team"],
        "rewritten_question": "",
        "retrieved_chunks": [],
        "retry_count": 0,
        "is_sufficient": False,
        "answer": ""
    }

    result = knowledge_graph.invoke(initial_state)

    answer = result["answer"]

    if expected["test_type"] == "abstention":
        passed = (
            not result["is_sufficient"]
            and ABSTENTION_MESSAGE in answer
        )

    else:
        # Use a separate expected phrase for answer validation
        # when available. Otherwise, use the retrieval expectation.
        expected_answer_content = expected.get(
            "expected_answer_content",
            expected["expected_content"]
        )

        passed = (
            result["is_sufficient"]
            and expected_answer_content.lower() in answer.lower()
            and expected["expected_document"].lower() in answer.lower()
            and expected["expected_section"].lower() in answer.lower()
        )

    return {
        "passed": passed,
        "answer": answer,
        "retry_count": result["retry_count"],
        "is_sufficient": result["is_sufficient"]
    }


def inspect_answer_evidence(expected):
    initial_state = {
        "question": expected["question"],
        "employee_team": expected["employee_team"],
        "rewritten_question": "",
        "retrieved_chunks": [],
        "retry_count": 0,
        "is_sufficient": False,
        "answer": ""
    }

    result = knowledge_graph.invoke(initial_state)

    print("\n" + "=" * 70)
    print("EVIDENCE INSPECTION")
    print("Question:", expected["question"])
    print("Evidence sufficient:", result["is_sufficient"])
    print("Retry count:", result["retry_count"])
    print("=" * 70)

    for index, chunk in enumerate(
        result["retrieved_chunks"][:5],
        start=1
    ):
        metadata = chunk["metadata"]

        print(f"\nRank: {index}")
        print("Full metadata:", metadata)
        print("Content:")
        print(chunk["content"])

    print("\n" + "=" * 70)
    print("GENERATED ANSWER")
    print("=" * 70)
    print(result["answer"])

def main():

    # 1. Initialize retrieval metrics.
    metrics = {
        "Vector retrieval": {"mrr": [], "precision": []},
        "Cross-Encoder": {"mrr": [], "precision": []},
        "Policy-aware ranking": {"mrr": [], "precision": []}
    }

    # 2. Initialize access-control metrics.
    access_control_metrics = {
        "passed": 0,
        "failed": 0
    }

    # 3. Initialize answer evaluation metrics.
    answer_metrics = {
        "passed": 0,
        "failed": 0,
        "results": []
    }

    # ==========================================
    # 4. RETRIEVAL EVALUATION
    # ==========================================

    for expected in evaluation_questions:
        if expected["test_type"] != "retrieval":
            continue

        results, reranked_results, final_results = evaluate_question(
            expected
        )

        if DEBUG:
            inspect_results(results, expected)

        # Vector retrieval metrics.
        vector_mrr = calculate_mrr(results, expected)
        vector_precision = calculate_precision_at_5(
            results,
            expected
        )

        metrics["Vector retrieval"]["mrr"].append(vector_mrr)
        metrics["Vector retrieval"]["precision"].append(
            vector_precision
        )

        # Cross-Encoder metrics.
        cross_mrr = calculate_mrr(reranked_results, expected)
        cross_precision = calculate_precision_at_5(
            reranked_results,
            expected
        )

        metrics["Cross-Encoder"]["mrr"].append(cross_mrr)
        metrics["Cross-Encoder"]["precision"].append(
            cross_precision
        )

        # Policy-aware ranking metrics.
        policy_mrr = calculate_mrr(final_results, expected)
        policy_precision = calculate_precision_at_5(
            final_results,
            expected
        )

        metrics["Policy-aware ranking"]["mrr"].append(policy_mrr)
        metrics["Policy-aware ranking"]["precision"].append(
            policy_precision
        )

    # ==========================================
    # 5. ACCESS CONTROL EVALUATION
    # ==========================================

    for expected in evaluation_questions:
        if expected["test_type"] != "access_control":
            continue

        is_authorized = evaluate_access_control(expected)

        if is_authorized:
            access_control_metrics["passed"] += 1
        else:
            access_control_metrics["failed"] += 1

    # ==========================================
    # 6. LANGGRAPH ANSWER AND ABSTENTION EVALUATION
    # ==========================================

    for expected in evaluation_questions:

        # Evaluate both answerable questions and abstention questions.
        if expected["test_type"] not in ("retrieval", "abstention"):
            continue

        result = evaluate_answer(expected)

        if result["passed"]:
            answer_metrics["passed"] += 1
        else:
            answer_metrics["failed"] += 1

        answer_metrics["results"].append({
            "question": expected["question"],
            "passed": result["passed"],
            "answer": result["answer"],
            "retry_count": result["retry_count"],
            "is_sufficient": result["is_sufficient"]
        })

    # ==========================================
    # 7. RETRIEVAL EVALUATION REPORT
    # ==========================================

    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION REPORT")
    print("=" * 70)

    print(
        f"{'Retrieval Stage':<25} "
        f"{'MRR':<12} "
        f"{'Precision@5':<12}"
    )

    for stage, values in metrics.items():

        if not values["mrr"]:
            print(f"{stage:<25} No questions evaluated")
            continue

        average_mrr = (
            sum(values["mrr"]) / len(values["mrr"])
        )

        average_precision = (
            sum(values["precision"]) / len(values["precision"])
        )

        print(
            f"{stage:<25} "
            f"{average_mrr:<12.3f} "
            f"{average_precision:<12.3f}"
        )

    # ==========================================
    # 8. ACCESS CONTROL REPORT
    # ==========================================

    total_access_tests = (
        access_control_metrics["passed"]
        + access_control_metrics["failed"]
    )

    access_pass_rate = (
        access_control_metrics["passed"]
        / total_access_tests * 100
        if total_access_tests > 0
        else 0.0
    )

    print("\n" + "=" * 70)
    print("ACCESS CONTROL EVALUATION REPORT")
    print("=" * 70)

    print(f"Total tests : {total_access_tests}")
    print(f"Passed      : {access_control_metrics['passed']}")
    print(f"Failed      : {access_control_metrics['failed']}")
    print(f"Pass rate   : {access_pass_rate:.2f}%")

    # ==========================================
    # 9. ANSWER QUALITY AND ABSTENTION REPORT
    # ==========================================

    total_answer_tests = (
        answer_metrics["passed"]
        + answer_metrics["failed"]
    )

    answer_pass_rate = (
        answer_metrics["passed"]
        / total_answer_tests * 100
        if total_answer_tests > 0
        else 0.0
    )

    print("\n" + "=" * 70)
    print("ANSWER QUALITY AND ABSTENTION REPORT")
    print("=" * 70)

    print(f"Total tests : {total_answer_tests}")
    print(f"Passed      : {answer_metrics['passed']}")
    print(f"Failed      : {answer_metrics['failed']}")
    print(f"Pass rate   : {answer_pass_rate:.2f}%")

    for item in answer_metrics["results"]:

        status = "PASS" if item["passed"] else "FAIL"

        print(f"\n[{status}] {item['question']}")
        print("Evidence sufficient:", item["is_sufficient"])
        print("Retry count:", item["retry_count"])

        if not item["passed"]:
            print("Answer:", item["answer"])

    # ==========================================
    # 10. OVERALL SUMMARY
    # ==========================================

    total_passed = (
        access_control_metrics["passed"]
        + answer_metrics["passed"]
    )

    total_failed = (
        access_control_metrics["failed"]
        + answer_metrics["failed"]
    )

    total_tests = total_passed + total_failed

    overall_pass_rate = (
        total_passed / total_tests * 100
        if total_tests > 0
        else 0.0
    )

    print("\n" + "=" * 70)
    print("OVERALL FUNCTIONAL EVALUATION")
    print("=" * 70)

    print(f"Total tests : {total_tests}")
    print(f"Passed      : {total_passed}")
    print(f"Failed      : {total_failed}")
    print(f"Pass rate   : {overall_pass_rate:.2f}%")

if __name__ == "__main__":
    main()