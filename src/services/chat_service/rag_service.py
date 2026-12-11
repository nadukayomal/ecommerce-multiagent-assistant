from time import perf_counter
from typing import Any, Dict, Iterator, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.retrievers import BaseRetriever

from src.prompts.rag_template import RAG_TEMPLATE
from src.infrastructure.db.qdrant_client import search_chunk
from src.services.ingest_service.embedder import BaseEmbedder
from src.utils.config_utils import get_rag_config
from src.utils.rag_utils import format_docs

RAG_CONFIG = get_rag_config()
RAG_SETTINGS = RAG_CONFIG["rag"]
RETRIEVAL_CONFIG = RAG_SETTINGS["retrieval"]
TOP_K_RESULTS = RETRIEVAL_CONFIG["top_k"]
SIMILARITY_THRESHOLD = RETRIEVAL_CONFIG["score_threshold"]


class QdrantRetriever(BaseRetriever):
    """Retrieve LangChain documents by searching the configured Qdrant store.

    Args:
        embedder: Configured embedding provider used for query vectors.
        top_k: Maximum number of matching chunks to retrieve.
        score_threshold: Minimum similarity score accepted from Qdrant.
    """

    embedder: BaseEmbedder
    top_k: int = TOP_K_RESULTS
    score_threshold: float = SIMILARITY_THRESHOLD

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """Embed a query and return its matching Qdrant documents.

        Args:
            query: User question to search for.
            run_manager: LangChain callback manager for this retrieval run.

        Returns:
            Matching documents with source and score metadata.
        """
        query_vector = self.embedder.embed_query(query)
        hits = search_chunk(
            query_vector=query_vector,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )

        seen_parents: set[str] = set()
        documents: List[Document] = []
        for hit in hits:
            parent_text = hit.get("parent_text")
            parent_id = hit.get("parent_id")

            # A parent can produce multiple matching children; include it once.
            if parent_id and parent_id in seen_parents:
                continue
            if parent_id:
                seen_parents.add(parent_id)

            page_content = parent_text if parent_text else hit["chunk_text"]
            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        "url": hit.get("url", ""),
                        "title": hit.get("title", ""),
                        "strategy": hit.get("strategy", ""),
                        "chunk_index": hit.get("chunk_index", 0),
                        "score": hit.get("score", 0.0),
                        "child_text": hit["chunk_text"],
                    },
                )
            )
        return documents


def build_rag_chain(
    retriever: BaseRetriever,
    llm: Any,
    k: int = TOP_K_RESULTS,
    template: str = RAG_TEMPLATE,
) -> Runnable:
    """Build a LangChain pipeline that retrieves context and generates answers.

    Args:
        retriever: Component that returns relevant documents for a question.
        llm: Language model used to answer the question.
        k: Maximum number of documents requested from a Qdrant retriever.
        template: Prompt containing context and question placeholders.

    Returns:
        A runnable chain that accepts a question and returns an answer string.
    """
    if isinstance(retriever, QdrantRetriever):
        retriever.top_k = k

    rag_prompt = ChatPromptTemplate.from_template(template)

    # Map retrieved documents to context while retaining the original question.
    rag_chain = (
        RunnableParallel(
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
        )
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


class RAGService:
    """Answer user questions using retrieved knowledge-base documents."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        llm: Any,
        k: int = TOP_K_RESULTS,
        score_threshold: float = SIMILARITY_THRESHOLD,
    ) -> None:
        """Create a Qdrant retriever and its answer-generation chain.

        Args:
            embedder: Configured embedding provider used for retrieval.
            llm: Language model used to generate answers.
            k: Maximum number of Qdrant matches to retrieve.
            score_threshold: Minimum similarity score for Qdrant matches.

        Returns:
            None.
        """
        self.embedder = embedder
        self.llm = llm
        self.k = k

        self.retriever = QdrantRetriever(
            embedder=embedder,
            top_k=k,
            score_threshold=score_threshold,
        )
        self.chain = build_rag_chain(self.retriever, llm, k)

    def generate(self, user_query: str) -> Dict[str, Any]:
        """Retrieve evidence and generate one answer.

        Args:
            user_query: Question to answer using the knowledge base.

        Returns:
            Answer text, source documents, source URLs, timing, and document count.
        """
        start = perf_counter()

        evidence = self.retriever.invoke(user_query)
        answer = self.chain.invoke(user_query)
        if not answer.strip():
            raise RuntimeError(
                "The chat model returned an empty answer. Its response may have "
                "reached the token limit before producing final text."
            )
        elapsed = perf_counter() - start
        evidence_urls = list(
            dict.fromkeys(
                doc.metadata["url"]
                for doc in evidence
                if doc.metadata.get("url")
            )
        )

        return {
            "answer": answer,
            "evidence": evidence,
            "evidence_urls": evidence_urls,
            "generation_time": elapsed,
            "num_docs": len(evidence),
        }

    def stream(self, query: str) -> Iterator[str]:
        """Yield answer text chunks as the language model generates them.

        Args:
            query: User question to answer.

        Returns:
            An iterator of generated answer text chunks.
        """
        for chunk in self.chain.stream(query):
            yield chunk

    def batch(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Generate one answer for each question in a sequence.

        Args:
            queries: User questions to answer.

        Returns:
            Per-question result dictionaries in the format returned by generate.
        """
        return [self.generate(query) for query in queries]
