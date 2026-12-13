"""Print product and customer names stored in the Supabase database.

Run this module from the project root with
``python -m src.api.routers.chat``. Database access uses the shared SQLAlchemy
session configured by ``SUPABASE_DB_URL``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.infrastructure.db.crm_models import Customer, Product
from src.infrastructure.db.sql_client import get_session


def print_product_and_customer_names() -> None:
    """Fetch and print product names and customer names from Supabase.

    Args:
        None.

    Returns:
        None. Results are printed to the terminal.

    Raises:
        Exception: Re-raises database errors after logging them.
    """
    logger.info("Starting Supabase name lookup")
    session = None
    try:
        logger.info("Opening database session")
        session = get_session()

        logger.info("Fetching product names")
        product_rows = (
            session.query(Product.name)
            .order_by(Product.name.asc())
            .all()
        )
        product_names: List[str] = [name for (name,) in product_rows]
        logger.info("Fetched {} product name(s)", len(product_names))

        logger.info("Fetching customer names")
        customer_rows = (
            session.query(Customer.full_name)
            .order_by(Customer.full_name.asc())
            .all()
        )
        customer_names: List[str] = [name for (name,) in customer_rows]
        logger.info("Fetched {} customer name(s)", len(customer_names))

        print("\nProduct names:")
        if product_names:
            for name in product_names:
                print(f"- {name}")
        else:
            print("No products found.")

        print("\nCustomer names:")
        if customer_names:
            for name in customer_names:
                print(f"- {name}")
        else:
            print("No customers found.")
    except Exception:
        logger.exception("Could not fetch names from Supabase")
        raise
    finally:
        if session is not None:
            logger.info("Closing database session")
            session.close()


if __name__ == "__main__":
    print_product_and_customer_names()
