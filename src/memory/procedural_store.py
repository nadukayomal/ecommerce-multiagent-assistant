
"""
Procedural Memory Store for the E-commerce Customer Support AI Agent.

This module stores, updates, retrieves, and deactivates reusable
customer-support workflows in Supabase PostgreSQL using pgvector.

Procedural memory represents knowledge about HOW the AI agent should
perform a task. It contains reusable workflows, instructions, conditions,
and examples that help the agent handle customer requests consistently.

Example procedures:
    - process_return_request
    - handle_refund_inquiry
    - create_support_ticket
    - handle_damaged_product_complaint
    - check_order_shipment
    - handle_order_cancellation
    - recommend_products

Each procedure contains:
    - name: Unique procedure name.
    - description: Explanation of the workflow.
    - steps: Ordered instructions for performing the workflow.
    - context_when: Situations in which the procedure should be used.
    - conditions: Business rules and conditions for execution.
    - examples: Example customer requests or scenarios.
    - category: E-commerce workflow category.
    - embedding: Vector representation for semantic retrieval.

Procedures are shared business knowledge and are generally not tied
to an individual customer.

Important:
    Procedural memory provides workflow guidance. It does not replace
    live CRM operations, authorization checks, business-rule validation,
    or confirmation of transactional data.

    For example, a refund procedure may explain how to process a refund,
    but the actual refund status must be retrieved from the CRM or
    payment provider.
"""

import json

from typing import Any, Dict, List, Optional
from uuid import UUID

from loguru import logger
from sqlalchemy import text

from src.infrastructure.db.sql_client import get_sql_engine
from src.services.ingest_service.embedder import get_embedder
from src.memory.memory_schemas import Procedure
from src.utils.config_utils import get_rag_config


def _parse_json_field(value: Any, default: Any) -> Any:
    """
    Convert a database JSON/JSONB value into a Python object.

    PostgreSQL drivers may return JSONB values as already-decoded Python
    objects or as JSON strings, depending on the database configuration.

    Args:
        value: Value retrieved from a JSONB database column.
        default: Value returned when the database field is NULL.

    Returns:
        The decoded Python object, or the supplied default when the
        database value is NULL.

    Raises:
        json.JSONDecodeError: If a string contains invalid JSON.
    """
    if value is None:
        return default

    if isinstance(value, (dict, list)):
        return value

    if isinstance(value, str):
        return json.loads(value)

    return default


class ProceduralMemoryStore:
    """
    Manage reusable e-commerce customer-support procedures.

    This class provides persistent procedural memory using Supabase
    PostgreSQL and pgvector.

    It supports:
        - Storing new support workflows.
        - Semantic retrieval of relevant procedures.
        - Retrieving a procedure by its exact name.
        - Listing active procedures.
        - Updating existing procedures.
        - Deactivating outdated procedures.

    Semantic retrieval allows the agent to find a procedure even when
    the customer's wording differs from the stored procedure name.

    Attributes:
        engine: SQLAlchemy database engine used to access Supabase.
        embeddings: Embedding model used to create procedure vectors
            and embed incoming search queries.

    Database table:
        mem_procedures

    Expected columns:
        id, name, description, steps, context_when, conditions,
        examples, embedding, category, active, version, created_at,
        updated_at.
    """

    def __init__(self):
        """
        Initialize the procedural memory store.

        Loads the database engine and the default embedding model.

        Returns:
            None.

        Raises:
            Exception: If the database engine or embedding model
                cannot be initialized.
        """
        self.engine = get_sql_engine()
        embedding_config = get_rag_config()["rag"]["embedding"]
        embedder_options = {
            "provider": embedding_config["provider"],
            "model": embedding_config.get("model"),
            "dimensions": embedding_config.get("dimensions"),
        }
        if embedding_config.get("device") is not None:
            embedder_options["device"] = embedding_config["device"]
        self.embeddings = get_embedder(**embedder_options)

        logger.info(
            "Procedural memory store initialized (Supabase + pgvector)"
        )

    def store_procedure(
        self,
        name: str,
        description: str,
        steps: List[Dict[str, Any]],
        context_when: Optional[str] = None,
        conditions: Optional[Dict[str, Any]] = None,
        examples: Optional[List[str]] = None,
        category: Optional[str] = None,
    ) -> UUID:
        """
        Store a new reusable e-commerce support procedure.

        The procedure description and its intended usage context are
        converted into an embedding. The procedure and its embedding
        are then persisted in the mem_procedures table.

        The embedding enables the AI agent to retrieve the procedure
        through semantic similarity rather than exact keyword matching.

        Args:
            name: Unique identifier/name of the procedure.
                Example: "process_return_request".

            description: Natural-language explanation of what the
                procedure accomplishes.

            steps: Ordered list of workflow steps. Each step should
                describe an action or decision in the workflow.

            context_when: Description of the situations in which
                the procedure should be retrieved.

            conditions: Optional dictionary containing business rules,
                eligibility requirements, or decision conditions.

            examples: Optional list of customer requests or scenarios
                that the procedure can handle.

            category: Optional workflow category, such as "returns",
                "refunds", "orders", "shipping", or "support".

        Returns:
            UUID: Database identifier of the newly stored procedure.

        Raises:
            ValueError: If the procedure name, description, or steps
                are invalid.
            Exception: If embedding generation or database insertion
                fails.

        Example:
            procedure_id = store.store_procedure(
                name="process_return_request",
                description="Guide customers through returning products.",
                steps=[
                    {"step": 1, "action": "Identify the customer and order."},
                    {"step": 2, "action": "Check return eligibility."},
                    {"step": 3, "action": "Create a return request in CRM."},
                ],
                context_when="Customer wants to return a purchased product.",
                category="returns",
            )
        """
        if not name or not name.strip():
            raise ValueError("Procedure name cannot be empty.")

        if not description or not description.strip():
            raise ValueError("Procedure description cannot be empty.")

        if not isinstance(steps, list) or not steps:
            raise ValueError("Procedure steps must be a non-empty list.")

        embed_text = (
            f"{description.strip()}. "
            f"Context: {context_when or 'General e-commerce support workflow'}"
        )

        embedding = self.embeddings.embed_query(embed_text)

        if not embedding:
            raise ValueError("Failed to generate procedure embedding.")

        query = text("""
            INSERT INTO mem_procedures (
                name,
                description,
                context_when,
                steps,
                conditions,
                examples,
                embedding,
                category
            )
            VALUES (
                :name,
                :description,
                :context_when,
                CAST(:steps AS jsonb),
                CAST(:conditions AS jsonb),
                CAST(:examples AS jsonb),
                CAST(:embedding AS vector),
                :category
            )
            RETURNING id
        """)

        try:
            with self.engine.begin() as conn:
                result = conn.execute(
                    query,
                    {
                        "name": name.strip(),
                        "description": description.strip(),
                        "context_when": context_when,
                        "steps": json.dumps(steps),
                        "conditions": (
                            json.dumps(conditions)
                            if conditions is not None else None
                        ),
                        "examples": (
                            json.dumps(examples)
                            if examples is not None else None
                        ),
                        "embedding": str(embedding),
                        "category": category,
                    },
                )

                procedure_id = result.scalar_one()

            logger.info(
                "Stored procedure '{}' with ID {}",
                name,
                procedure_id,
            )

            return (
                procedure_id
                if isinstance(procedure_id, UUID)
                else UUID(str(procedure_id))
            )

        except Exception:
            logger.exception(
                "Failed to store procedure '{}'",
                name,
            )
            raise

    def query_procedures(
        self,
        query_text: str,
        top_k: int = 3,
        threshold: float = 0.3,
        category: Optional[str] = None,
    ) -> List[Procedure]:
        """
        Retrieve relevant procedures using semantic similarity.

        The incoming query is converted into an embedding. pgvector
        compares it against the stored procedure embeddings using
        cosine distance.

        Only active procedures are considered.

        Args:
            query_text: Natural-language description of the task or
                customer request for which a procedure is needed.

            top_k: Maximum number of procedures to retrieve.
                Defaults to 3.

            threshold: Minimum cosine similarity required for a result.
                Defaults to 0.3. This value should be tuned using
                retrieval evaluation with the selected embedding model.

            category: Optional category filter. When supplied, only
                active procedures belonging to this category are searched.

        Returns:
            List[Procedure]: Matching procedures ordered by semantic
                relevance, including their similarity scores.

        Raises:
            ValueError: If the query is empty, top_k is invalid, or
                threshold is outside the supported range.
            Exception: If embedding generation or database retrieval fails.

        Example:
            procedures = store.query_procedures(
                query_text="Customer wants to send back a damaged laptop.",
                top_k=3,
                threshold=0.65,
                category="returns",
            )
        """
        if not query_text or not query_text.strip():
            raise ValueError("Procedure search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        query_embedding = self.embeddings.embed_query(query_text)

        if not query_embedding:
            raise ValueError("Failed to generate query embedding.")

        category_filter = ""

        params = {
            "query_embedding": str(query_embedding),
            "threshold": threshold,
            "top_k": top_k,
        }

        if category is not None:
            category_filter = "AND category = :category"
            params["category"] = category

        query = text(f"""
            SELECT
                id,
                name,
                description,
                steps,
                context_when,
                conditions,
                examples,
                category,
                1 - (
                    embedding <=> CAST(:query_embedding AS vector)
                ) AS similarity
            FROM mem_procedures
            WHERE active = TRUE
                {category_filter}
                AND 1 - (
                    embedding <=> CAST(:query_embedding AS vector)
                ) >= :threshold
            ORDER BY
                embedding <=> CAST(:query_embedding AS vector)
            LIMIT :top_k
        """)

        try:
            with self.engine.begin() as conn:
                # Relevant when the table uses an IVFFlat index.
                # SET LOCAL limits this setting to the current transaction.
                conn.execute(text("SET LOCAL ivfflat.probes = 10"))

                results = conn.execute(query, params).fetchall()

            procedures = []

            for row in results:
                steps = _parse_json_field(row.steps, [])
                conditions = _parse_json_field(row.conditions, None)
                examples = _parse_json_field(row.examples, [])

                procedures.append(
                    Procedure(
                        id=str(row.id),
                        name=row.name,
                        description=row.description,
                        steps=steps,
                        context_when=row.context_when,
                        conditions=conditions,
                        examples=examples,
                        category=row.category,
                        similarity=float(row.similarity),
                    )
                )

            logger.info(
                "Found {} relevant procedures for query '{}'",
                len(procedures),
                query_text[:60],
            )

            return procedures

        except Exception:
            logger.exception(
                "Failed to retrieve procedures for query '{}'",
                query_text[:60],
            )
            raise

    def get_procedure_by_name(
        self,
        name: str,
    ) -> Optional[Procedure]:
        """
        Retrieve an active procedure using its exact name.

        Unlike query_procedures(), this method does not perform semantic
        search. It is useful when the orchestrator already knows the
        exact procedure identifier.

        Args:
            name: Exact unique name of the procedure.

        Returns:
            Procedure: The matching active procedure.
            None: If no active procedure with that name exists.

        Raises:
            ValueError: If the procedure name is empty.
            Exception: If database retrieval or JSON parsing fails.
        """
        if not name or not name.strip():
            raise ValueError("Procedure name cannot be empty.")

        query = text("""
            SELECT
                id,
                name,
                description,
                steps,
                context_when,
                conditions,
                examples,
                category
            FROM mem_procedures
            WHERE name = :name
              AND active = TRUE
        """)

        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    query,
                    {"name": name.strip()},
                ).fetchone()

            if result is None:
                return None

            return Procedure(
                id=str(result.id),
                name=result.name,
                description=result.description,
                steps=_parse_json_field(result.steps, []),
                context_when=result.context_when,
                conditions=_parse_json_field(result.conditions, None),
                examples=_parse_json_field(result.examples, []),
                category=result.category,
            )

        except Exception:
            logger.exception(
                "Failed to retrieve procedure '{}'",
                name,
            )
            raise

    def list_all_procedures(
        self,
        category: Optional[str] = None,
    ) -> List[Procedure]:
        """
        Retrieve all active procedures, optionally filtered by category.

        This method is useful for inspecting the available workflows
        or building an administrative procedure-management interface.

        Args:
            category: Optional category filter, such as "returns",
                "orders", "refunds", or "shipping".

        Returns:
            List[Procedure]: Active procedures ordered by category
                and name, or by name within the requested category.

        Raises:
            Exception: If database retrieval or JSON parsing fails.
        """
        if category is not None:
            query = text("""
                SELECT
                    id,
                    name,
                    description,
                    steps,
                    context_when,
                    conditions,
                    examples,
                    category
                FROM mem_procedures
                WHERE active = TRUE
                  AND category = :category
                ORDER BY name
            """)

            params = {"category": category}

        else:
            query = text("""
                SELECT
                    id,
                    name,
                    description,
                    steps,
                    context_when,
                    conditions,
                    examples,
                    category
                FROM mem_procedures
                WHERE active = TRUE
                ORDER BY category, name
            """)

            params = {}

        try:
            with self.engine.connect() as conn:
                results = conn.execute(query, params).fetchall()

            procedures = []

            for row in results:
                procedures.append(
                    Procedure(
                        id=str(row.id),
                        name=row.name,
                        description=row.description,
                        steps=_parse_json_field(row.steps, []),
                        context_when=row.context_when,
                        conditions=_parse_json_field(row.conditions, None),
                        examples=_parse_json_field(row.examples, []),
                        category=row.category,
                    )
                )

            logger.info(
                "Retrieved {} active procedures",
                len(procedures),
            )

            return procedures

        except Exception:
            logger.exception("Failed to list active procedures")
            raise

    def update_procedure(
        self,
        name: str,
        description: Optional[str] = None,
        steps: Optional[List[Dict[str, Any]]] = None,
        context_when: Optional[str] = None,
        conditions: Optional[Dict[str, Any]] = None,
        examples: Optional[List[str]] = None,
        category: Optional[str] = None,
    ) -> bool:
        """
        Update an existing active procedure and regenerate its embedding.

        Only supplied, non-None fields replace the existing values.
        The updated description and context are embedded again so that
        semantic retrieval reflects the latest procedure content.

        The procedure version is incremented and updated_at is refreshed.

        Args:
            name: Exact name of the procedure to update.
            description: Optional replacement description.
            steps: Optional replacement list of workflow steps.
            context_when: Optional replacement usage context.
            conditions: Optional replacement business conditions.
            examples: Optional replacement examples.
            category: Optional replacement category.

        Returns:
            True: If the procedure was successfully updated.
            False: If no active procedure with that name exists.

        Raises:
            ValueError: If the procedure name or supplied replacement
                fields are invalid.
            Exception: If embedding generation or database update fails.

        Note:
            Passing None means "keep the existing value". To explicitly
            clear a nullable field, this interface would need a separate
            sentinel or a dedicated clear operation.
        """
        if not name or not name.strip():
            raise ValueError("Procedure name cannot be empty.")

        current = self.get_procedure_by_name(name)

        if current is None:
            logger.warning(
                "Procedure '{}' not found for update",
                name,
            )
            return False

        new_desc = (
            description if description is not None
            else current.description
        )

        new_steps = (
            steps if steps is not None
            else current.steps
        )

        new_context = (
            context_when if context_when is not None
            else current.context_when
        )

        new_conditions = (
            conditions if conditions is not None
            else current.conditions
        )

        new_examples = (
            examples if examples is not None
            else current.examples
        )

        new_category = (
            category if category is not None
            else current.category
        )

        if not new_desc or not new_desc.strip():
            raise ValueError("Procedure description cannot be empty.")

        if not isinstance(new_steps, list) or not new_steps:
            raise ValueError("Procedure steps must be a non-empty list.")

        embed_text = (
            f"{new_desc.strip()}. "
            f"Context: {new_context or 'General e-commerce support workflow'}"
        )

        embedding = self.embeddings.embed_query(embed_text)

        if not embedding:
            raise ValueError("Failed to generate updated procedure embedding.")

        query = text("""
            UPDATE mem_procedures
            SET
                description = :description,
                steps = CAST(:steps AS jsonb),
                context_when = :context_when,
                conditions = CAST(:conditions AS jsonb),
                examples = CAST(:examples AS jsonb),
                category = :category,
                embedding = CAST(:embedding AS vector),
                version = version + 1,
                updated_at = NOW()
            WHERE name = :name
              AND active = TRUE
        """)

        try:
            with self.engine.begin() as conn:
                result = conn.execute(
                    query,
                    {
                        "name": name.strip(),
                        "description": new_desc,
                        "steps": json.dumps(new_steps),
                        "context_when": new_context,
                        "conditions": (
                            json.dumps(new_conditions)
                            if new_conditions is not None else None
                        ),
                        "examples": (
                            json.dumps(new_examples)
                            if new_examples is not None else None
                        ),
                        "category": new_category,
                        "embedding": str(embedding),
                    },
                )

            if result.rowcount == 0:
                logger.warning(
                    "Procedure '{}' was not updated",
                    name,
                )
                return False

            logger.info(
                "Updated procedure '{}' to a new version",
                name,
            )

            return True

        except Exception:
            logger.exception(
                "Failed to update procedure '{}'",
                name,
            )
            raise

    def deactivate_procedure(
        self,
        name: str,
    ) -> bool:
        """
        Deactivate a procedure without physically deleting it.

        Deactivated procedures remain in the database for historical
        reference but are excluded from normal retrieval because
        semantic searches filter on active = TRUE.

        This is useful when a business workflow becomes outdated,
        is replaced by a new process, or is no longer permitted.

        Args:
            name: Exact name of the procedure to deactivate.

        Returns:
            True: If an active procedure was successfully deactivated.
            False: If no active procedure with that name exists.

        Raises:
            ValueError: If the procedure name is empty.
            Exception: If the database update fails.
        """
        if not name or not name.strip():
            raise ValueError("Procedure name cannot be empty.")

        query = text("""
            UPDATE mem_procedures
            SET
                active = FALSE,
                updated_at = NOW()
            WHERE name = :name
              AND active = TRUE
        """)

        try:
            with self.engine.begin() as conn:
                result = conn.execute(
                    query,
                    {"name": name.strip()},
                )

            if result.rowcount > 0:
                logger.info(
                    "Deactivated procedure '{}'",
                    name,
                )
                return True

            logger.warning(
                "Procedure '{}' not found or already inactive",
                name,
            )

            return False

        except Exception:
            logger.exception(
                "Failed to deactivate procedure '{}'",
                name,
            )
            raise
