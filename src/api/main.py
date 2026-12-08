from fastapi import FastAPI, Depends
from pydantic import BaseModel, Field
from src.api.auth import get_current_employee_team
from src.embeddings.ollama_embeddings import OllamaEmbeddingService
from src.vectorstore.chroma_store import ChromaStore
from src.rag.document_retrieval_service import KnowledgeRetrieval
from src.rag.knowledge_reranker import KnowledgeReranker
from src.rag.answer_generator import AnswerGenerator
from src.agent.graph import build_knowledge_graph

app = FastAPI(
    title="Secure Knowledge Assistant API",
    description="API for securely querying company knowledge",
    version="1.0.0"
)

# 1. Initialize dependencies
embedding_service = OllamaEmbeddingService()
chroma_store = ChromaStore()

retrieval_service = KnowledgeRetrieval(
    embedding_service,
    chroma_store
)

knowledge_reranker = KnowledgeReranker()
answer_generator = AnswerGenerator()

# 2. Initialize LangGraph workflow
knowledge_graph = build_knowledge_graph(
    retrieval_service=retrieval_service,
    knowledge_reranker=knowledge_reranker,
    answer_generator=answer_generator
)


# 3. Define request schema
class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000
    )


# 4. Define API endpoint
@app.post("/ask")
def ask_question(
    request: AskRequest,
    employee_team: str = Depends(get_current_employee_team)
):
    # Initialize LangGraph state.
    initial_state = {
        "question": request.question,
        "employee_team": employee_team,
        "rewritten_question": "",
        "retrieved_chunks": [],
        "retry_count": 0,
        "is_sufficient": False,
        "answer": ""
    }

    # Execute the LangGraph workflow.
    result = knowledge_graph.invoke(initial_state)

    return {
        "answer": result["answer"]
    }