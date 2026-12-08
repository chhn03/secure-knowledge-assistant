from src.embeddings.ollama_embeddings import OllamaEmbeddingService
from src.vectorstore.chroma_store import ChromaStore
from fundassist_ai_milestone1.src.rag.knowledge_reranker import KnowledgeReranker
from fundassist_ai_milestone1.src.rag.knowledge_reranker import detect_policy_intent
from src.rag.document_retrieval_service import KnowledgeRetrieval
# from src.rag.document_ingestion import KnowledgeIngestion
# from src.security.access_control import allowed_teams;

embedding_service = OllamaEmbeddingService()
chroma_store = ChromaStore()

# ingestion = KnowledgeIngestion(embedding_service, chroma_store)

# query = "annual leave policy"

# query_embedding = embedding_service.embed_query(query)

# teams = allowed_teams("finance");

# where = {
#         "team": {
#             "$in": teams
#         }
#     }

# results = chroma_store.search(
#     query_embedding=query_embedding,
#     knowledge_base="company",
#     n_results=3,
#     where = where
# )

retrieval_service = KnowledgeRetrieval(embedding_service, chroma_store)
questions = [
    "What is the current annual leave entitlement?",
    "How many annual leave days were available under the previous policy?",
    "What is the employee back-to-work programme?"
]
reranker = KnowledgeReranker()

for question in questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    results = retrieval_service.retrieve(
        question=question,
        employee_team="hr",
        n_results=10
    )

    reranked_results = reranker.rerank(
        question=question,
        results=results,
        top_k=5
    )

    intent = detect_policy_intent(question)

    final_results = reranker.apply_policy_preference(
        reranked_results,
        intent
    )

    for rank, item in enumerate(final_results, start=1):
        print(
            rank,
            item["metadata"].get("document_title"),
            item["metadata"].get("status"),
            item["metadata"].get("version"),
            item["rerank_score"]
        )