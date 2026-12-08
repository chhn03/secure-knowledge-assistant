from src.rag.knowledge_assistant import KnowledgeAssistant
from src.rag.knowledge_reranker import KnowledgeReranker
from src.rag.document_retrieval_service import KnowledgeRetrieval
from src.rag.answer_generator import AnswerGenerator
from src.embeddings.ollama_embeddings import OllamaEmbeddingService
from src.vectorstore.chroma_store import ChromaStore

embedding_service = OllamaEmbeddingService()
chroma_store = ChromaStore()

retrieval_service = KnowledgeRetrieval(embedding_service, chroma_store)
knowledge_reranker = KnowledgeReranker()
answer_generator = AnswerGenerator()
assistant = KnowledgeAssistant(retrieval_service, knowledge_reranker, answer_generator)

question = "What is the severance payment formula, including how partial years of service are calculated?"
employee_team = "hr"
answer = assistant.ask(question, employee_team)
print(answer)