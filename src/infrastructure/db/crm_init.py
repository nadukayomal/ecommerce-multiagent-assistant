"""
CRM database schema verification and initialization for e-commerce support.

Verifies the 10 e-commerce CRM tables in Supabase PostgreSQL and can apply
the dynamically generated schema from ``generate_supabase_schema()``.
"""

from loguru import logger
from sqlalchemy import bindparam, text

from src.infrastructure.db.supabase_schema import generate_supabase_schema
from .sql_client import get_sql_engine


CRM_TABLES = [
    "customers",
    "categories",
    "products",
    "orders",
    "order_items",
    "payments",
    "shipments",
    "support_tickets",
    "ticket_messages",
    "return_requests",
]


def check_crm_schema() -> bool:
    """
    Return True if all 10 e-commerce CRM tables exist in the public schema.
    """
    engine = get_sql_engine()
    query = text(
                    """
                    SELECT tablename
                    FROM pg_tables
                    WHERE schemaname = 'public'
                    AND tablename IN :tables
                    """
                    ).bindparams(bindparam("tables", expanding=True))

    with engine.connect() as conn:
        result = conn.execute(query, {"tables": CRM_TABLES})
        existing = {row[0] for row in result}

    missing = set(CRM_TABLES) - existing

    if missing:
        logger.warning("Missing CRM tables: {}", sorted(missing))
        return False

    logger.info("All {} CRM tables exist.", len(CRM_TABLES))
    return True


def init_crm_schema(apply_if_missing: bool = False) -> bool:
    """
    Verify CRM tables exist, optionally applying the generated Supabase DDL.

    Args:
        apply_if_missing: When True, executes ``generate_supabase_schema()``
                        if any required CRM table is missing.

    Returns:
        True if all required CRM tables are present after the check/apply step.
    """
    if check_crm_schema():
        logger.info("CRM schema already verified in Supabase.")
        return True

    if not apply_if_missing:
        logger.warning(
            "CRM tables missing — run schema generator or 'make init-supabase' to apply DDL."
        )
        return False

    engine = get_sql_engine()
    ddl = generate_supabase_schema()

    with engine.begin() as conn:
        conn.exec_driver_sql(ddl)

    return check_crm_schema()


if __name__ == "__main__":
    if check_crm_schema():
        logger.success("CRM schema verification passed.")
    else:
        logger.warning("CRM schema verification failed.")
