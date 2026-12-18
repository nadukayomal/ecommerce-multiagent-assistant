"""Public package interface for the e-commerce CRM service layer.

What happens in this file:
    Re-exports the primary CRM service classes and singleton factory functions
    from ``crm_db_client`` and ``crm_llm_data_generation`` via ``__all__``:
    - ``CRMDatabaseClient``, ``get_crm_client``
    - ``EcommerceDataGenerator``, ``get_data_generator``

Why this file exists:
    Callers such as FastAPI routers, seed/evaluation scripts, and agent
    services should import from ``src.services.crm_service`` without coupling to
    internal module filenames or file layout. Centralizing the public surface
    here allows internal refactoring without breaking downstream imports.
"""

from .crm_db_client import CRMDatabaseClient, get_crm_client
from .crm_llm_data_generation import EcommerceDataGenerator, get_data_generator

__all__ = [
    "CRMDatabaseClient",
    "get_crm_client",
    "EcommerceDataGenerator",
    "get_data_generator",
]
