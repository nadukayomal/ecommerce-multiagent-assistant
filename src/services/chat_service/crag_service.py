"""
Corrective RAG service for confidence-based document retrieval.

The service first retrieves the configured number of documents, estimates
retrieval confidence, and expands the search when confidence is too low.

"""

import time

from loguru import logger
from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever

from src.prompts.rag_template import RAG_TEMPLATE
from src.services.chat_service.rag_service import QdrantRetriever
from src.utils.config_utils import get_rag_config
from src.utils.rag_utils import calculate_confidence, format_docs

CRAG_CONFIG = get_rag_config()["crag"]
crag_confidence_threshold = CRAG_CONFIG["crag_confidence_threshold"]
crag_expanded_k = CRAG_CONFIG["crag_expanded_k"]
top_k_results = CRAG_CONFIG["top_k_results"]


class CRAGService:
    """Retrieve evidence and generate answers with corrective retrieval."""

    def __init__(
                self,
                retriever: BaseRetriever,
                llm: Any,
                initial_k: int = top_k_results,
                expanded_k: int = crag_expanded_k,
                ) -> None:
        
        """Create a CRAG service with its retriever and language model.

        Args:
            retriever: LangChain retriever used to search for evidence.
            llm: Language model used to generate the final answer.
            initial_k: Number of documents requested in the first search.
            expanded_k: Number of documents requested after low confidence.

        Returns:
            None.
        """
        self.retriever = retriever
        self.llm = llm
        self.initial_k = initial_k
        self.expanded_k = expanded_k

        self.prompt = ChatPromptTemplate.from_template(RAG_TEMPLATE)

    def _set_k(self, k: int) -> None:
        """
        Set the number of documents requested from the retriever.

        Args:
            k: Number of documents to retrieve.

        Returns:
            None.
        """
        if isinstance(self.retriever, QdrantRetriever):
            self.retriever.top_k = k
        elif hasattr(self.retriever, "search_kwargs"):
            self.retriever.search_kwargs["k"] = k

    def generate(
                self,
                query: str,
                confidence_threshold: float = crag_confidence_threshold,
                ) -> Dict[str, Any]:
        """
        Generate an answer and retry retrieval when confidence is low.

        Args:
            query: User question to answer from retrieved evidence.
            confidence_threshold: Minimum confidence required to skip
                expanded retrieval.

        Returns:
            Answer, confidence scores, correction status, evidence, and timing.
        """
        logger.info(f"Query : {query}")
        logger.info(f"confidence threshold : {confidence_threshold}")
        logger.info(f"Initial retrieval (k={self.initial_k})...")

        self._set_k(self.initial_k)

        # Step 1: Initial retrieval
        docs_initial = self.retriever.invoke(query)
        confidence_initial = calculate_confidence(docs_initial, query)

        logger.info(f"Confidence: {confidence_initial:.2f}")

        # Step 2: Check if correction needed
        if confidence_initial >= confidence_threshold:
            logger.success("Confidence sufficient - proceeding with initial retrieval")
            final_docs = docs_initial
            confidence_final = confidence_initial
            correction_applied = False
        else:
            logger.warning(f"Low confidence - applying corrective retrieval...\n")

            #  Step 3: Corrective retrieval
            logger.info(f"Corrective retrieval (k={self.expanded_k}, expanded)...")

            # Expand k for more diverse results
            self._set_k(self.expanded_k)
            docs_corrected = self.retriever.invoke(query)
            confidence_final = calculate_confidence(docs_corrected, query)

            logger.info(f"Corrected confidence: {confidence_final:.2f}")
            improvement = (confidence_final - confidence_initial) * 100
            logger.info(f"Confidence improved by {improvement:.1f}%")

            final_docs = docs_corrected
            correction_applied = True

        # Step 4: Generate answer
        logger.info(f"\nGenerating answer...")

        start = time.time()

        # Format docs and generate
        context = format_docs(final_docs)
        prompt_input = {"context": context, "question": query}
        answer = (self.prompt | self.llm | StrOutputParser()).invoke(prompt_input)

        elapsed = time.time() - start

        # Extract evidence URLs
        evidence_urls = list(set([doc.metadata['url'] for doc in final_docs]))

        return {
            'answer': answer,
            'confidence_initial': confidence_initial,
            'confidence_final': confidence_final,
            'correction_applied': correction_applied,
            'docs_used': len(final_docs),
            'generation_time': elapsed,
            'evidence_urls': evidence_urls,
            'evidence': final_docs
        }

    def batch_generate(
                        self,
                        queries: List[str],
                        confidence_threshold: float = crag_confidence_threshold,
                        ) -> List[Dict[str, Any]]:
        """
        Generate CRAG answers for multiple questions.

        Args:
            queries: User questions to answer.
            confidence_threshold: Minimum confidence required to skip
                expanded retrieval for each question.

        Returns:
            A result dictionary for each input question.
        """
        results = []
        for query in queries:
            result = self.generate(query, confidence_threshold)
            results.append(result)
            
        return results
