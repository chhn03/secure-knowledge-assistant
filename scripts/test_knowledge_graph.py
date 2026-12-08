from src.agent.graph import build_knowledge_graph
from src.embeddings.ollama_embeddings import OllamaEmbeddingService
from src.vectorstore.chroma_store import ChromaStore
from src.rag.document_retrieval_service import KnowledgeRetrieval
from src.rag.knowledge_reranker import KnowledgeReranker
from src.rag.answer_generator import AnswerGenerator

# Initialize existing RAG services
embedding_service = OllamaEmbeddingService()
chroma_store = ChromaStore()

retrieval_service = KnowledgeRetrieval(
    embedding_service,
    chroma_store
)
knowledge_reranker = KnowledgeReranker()
answer_generator = AnswerGenerator()
# Build LangGraph
knowledge_graph = build_knowledge_graph(
    retrieval_service=retrieval_service,
    knowledge_reranker=knowledge_reranker,
    answer_generator=answer_generator
)

# Initial graph state
initial_state = {
    "question": "How much is the childcare voucher?",
    "employee_team": "hr",
    "rewritten_question": "",
    "retrieved_chunks": [],
    "retry_count": 0,
    "is_sufficient": False,
    "answer": ""
}

# Execute graph
result = knowledge_graph.invoke(initial_state)

print("\n========== LANGGRAPH RESULT ==========")
print("Answer:", result["answer"])
print("Retry count:", result["retry_count"])
print("Evidence sufficient:", result["is_sufficient"])
print("Retrieved chunks:", len(result["retrieved_chunks"]))
print("======================================")