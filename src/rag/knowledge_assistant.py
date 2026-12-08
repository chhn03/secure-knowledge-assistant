from src.rag.knowledge_reranker import detect_policy_intent

class KnowledgeAssistant:
    def __init__(
            self,
            retrieval_service,
            knowledge_reranker,
            answer_generator
    ):
        self.retrieval_service = retrieval_service
        self.knowledge_reranker = knowledge_reranker
        self.answer_generator = answer_generator

    def ask(self, question, employee_team):
        retrieved_results = self.retrieval_service.retrieve(
            question=question,
            employee_team=employee_team,
            n_results=10
        )

        reranked_results = self.knowledge_reranker.rerank(
            question=question,
            results=retrieved_results,
            top_k=10
        )

        intent = detect_policy_intent(question)

        final_results = self.knowledge_reranker.apply_policy_preference(
            reranked_results,
            intent
        )

        answer = self.answer_generator.generate_answer(
            question,
            final_results
        )
        return answer