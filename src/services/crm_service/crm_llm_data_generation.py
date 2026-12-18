"""LLM-powered synthetic e-commerce CRM data generator with template fallbacks.

What happens in this file:
    Implements ``EcommerceDataGenerator`` and its singleton accessor
    ``get_data_generator()`` (backed by ``chat_llm()`` from
    ``src.infrastructure.llm.llm_provider``) to synthesize domain-realistic
    e-commerce CRM records for seeding and testing Supabase PostgreSQL:
    - Customers (``generate_customers``)
    - Catalog products with round-robin category coverage (``generate_products``)
    - Customer support tickets (``generate_support_tickets``)
    - Product return/refund reasons (``generate_return_reasons``)
    - Checkout/delivery order notes (``generate_order_notes``)

    Core mechanisms:
    1. Prompted Structured JSON Generation: Instructs the chat LLM to return
       strict JSON arrays matching the fields expected by ``crm_models.py``.
    2. Defensive JSON Extraction: Strips conversational preambles and markdown
       fences by locating the outer array bounds (``[`` .. ``]``), parsing via
       ``json.loads()``, and slicing/padding to guarantee exact count ``n``.
    3. In-Memory Caching (``self._cache``): Caches generated payloads by
       parameterized key so repeated calls in the same process avoid redundant
       LLM API requests.
    4. Graceful Degradation: Every LLM call runs inside ``try / except``. If
       the LLM client is unconfigured, errors out, times out, or emits invalid
       JSON, deterministic template fallbacks cycle cleanly over built-in seed
       lists and disambiguate identifiers when ``n`` exceeds template length.

Why this file exists:
    Populating development, demo, and evaluation databases requires varied,
    realistic e-commerce records without hand-writing large static fixtures or
    failing when external LLM API credentials are absent in CI/offline runs.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence

from loguru import logger

from src.infrastructure.llm.llm_provider import chat_llm

DEFAULT_CATEGORIES: List[str] = [
    "Electronics",
    "Apparel",
    "Home & Kitchen",
    "Skincare & Personal Care",
    "Accessories",
]

_FALLBACK_CUSTOMER_TEMPLATES: List[Dict[str, str]] = [
    {
        "full_name": "Aarav Perera",
        "email_local": "aarav.perera",
        "phone": "+1-555-0101",
        "preferred_channel": "WEB",
        "city": "Austin",
        "country": "US",
        "tier": "GOLD",
    },
    {
        "full_name": "Maya Fernando",
        "email_local": "maya.fernando",
        "phone": "+1-555-0102",
        "preferred_channel": "EMAIL",
        "city": "Seattle",
        "country": "US",
        "tier": "STANDARD",
    },
    {
        "full_name": "Liam Chen",
        "email_local": "liam.chen",
        "phone": "+1-555-0103",
        "preferred_channel": "MOBILE",
        "city": "Chicago",
        "country": "US",
        "tier": "PLATINUM",
    },
    {
        "full_name": "Nadia Silva",
        "email_local": "nadia.silva",
        "phone": "+1-555-0104",
        "preferred_channel": "WHATSAPP",
        "city": "Boston",
        "country": "US",
        "tier": "STANDARD",
    },
    {
        "full_name": "Daniel Brooks",
        "email_local": "daniel.brooks",
        "phone": "+1-555-0105",
        "preferred_channel": "WEB",
        "city": "Denver",
        "country": "US",
        "tier": "GOLD",
    },
    {
        "full_name": "Priya Nair",
        "email_local": "priya.nair",
        "phone": "+1-555-0106",
        "preferred_channel": "EMAIL",
        "city": "San Jose",
        "country": "US",
        "tier": "STANDARD",
    },
]

_FALLBACK_PRODUCT_TEMPLATES: List[Dict[str, Any]] = [
    {
        "name": "Dual-Voltage Travel Hair Dryer",
        "description": "Compact foldable hair dryer with 100V-240V international voltage support.",
        "price": 49.99,
        "sku_prefix": "ELC-DRY",
        "stock_quantity": 45,
        "attributes": {"voltage": "100V-240V", "warranty_months": 12},
    },
    {
        "name": "Pre-Shrunk Organic Cotton Hoodie",
        "description": "Relaxed-fit fleece hoodie crafted from pre-shrunk combed cotton.",
        "price": 58.00,
        "sku_prefix": "APP-HOD",
        "stock_quantity": 120,
        "attributes": {"size": "M", "care": "Machine wash cold"},
    },
    {
        "name": "Insulated Stainless Steel Pour-Over Kettle",
        "description": "Gooseneck stovetop and electric-safe kettle with precision thermometer.",
        "price": 64.50,
        "sku_prefix": "HOM-KTL",
        "stock_quantity": 32,
        "attributes": {"capacity_ml": 900, "material": "304 Stainless Steel"},
    },
    {
        "name": "Paraben-Free Botanical Barrier Serum",
        "description": "Cruelty-free daily hydrating serum packaged in recycled glass.",
        "price": 34.00,
        "sku_prefix": "SKN-SRM",
        "stock_quantity": 80,
        "attributes": {"cruelty_free": True, "volume_ml": 30},
    },
    {
        "name": "RFID-Blocking Recycled Leather Cardholder",
        "description": "Slim everyday wallet made with post-consumer recycled materials.",
        "price": 29.95,
        "sku_prefix": "ACC-WLT",
        "stock_quantity": 95,
        "attributes": {"rfid_safe": True, "color": "Charcoal"},
    },
]

_FALLBACK_TICKET_TEMPLATES: List[Dict[str, str]] = [
    {
        "subject": "Promo code not applied at checkout",
        "description": "I placed my order two hours ago and forgot to enter the seasonal promo code.",
        "category": "ORDERS",
        "priority": "NORMAL",
    },
    {
        "subject": "Tracking link shows no movement for 3 days",
        "description": "My shipment has been stuck in transit without carrier scan updates since Tuesday.",
        "category": "DELIVERY",
        "priority": "HIGH",
    },
    {
        "subject": "Double charge pending on card statement",
        "description": "My payment attempt timed out once and now I see two pending authorizations.",
        "category": "PAYMENT",
        "priority": "URGENT",
    },
    {
        "subject": "Received wrong size for apparel order",
        "description": "Ordered size Medium based on the size guide, but the parcel contained Small.",
        "category": "RETURNS",
        "priority": "NORMAL",
    },
    {
        "subject": "Requesting price adjustment after sale",
        "description": "The jacket I bought four days ago went on sale today; can I claim store credit?",
        "category": "ORDERS",
        "priority": "LOW",
    },
]

_FALLBACK_RETURN_REASON_TEMPLATES: List[Dict[str, str]] = [
    {
        "reason": "Item arrived damaged during courier transit",
        "description": "Outer shipping box was crushed and the product casing had a visible crack.",
    },
    {
        "reason": "Ordered incorrect size according to chart",
        "description": "Fit is tighter than expected; requesting exchange or refund to original method.",
    },
    {
        "reason": "Received wrong SKU inside sealed package",
        "description": "Packing slip matches my order, but the item inside is a different variant.",
    },
    {
        "reason": "Product stopped working within first week",
        "description": "Device failed to power on after third use despite following care instructions.",
    },
    {
        "reason": "Color differs significantly from product photos",
        "description": "Actual finish looks much darker than shown on the storefront page.",
    },
]

_FALLBACK_ORDER_NOTES: List[str] = [
    "Please include complimentary gift wrapping and hide item prices on the packing slip.",
    "Leave parcel inside the covered porch; gate code is 4820 if courier arrives before 5 PM.",
    "Fragile glass items inside—please add extra cushioning and keep upright.",
    "Call phone number on arrival because the apartment intercom buzzer is out of order.",
    "Ship items together in a single eco-friendly box if possible to reduce packaging.",
]

_data_generator: Optional["EcommerceDataGenerator"] = None


def _extract_response_text(response: Any) -> str:
    """Normalize a LangChain LLM response or raw string into plain text.

    Reason:
        LangChain chat models return an ``AIMessage`` whose ``.content`` may be
        a string or a list of content blocks, while unit mocks may return a
        plain string directly.

    Args:
        response: Raw output returned by ``llm.invoke(...)``.

    Returns:
        Extracted string representation of the response content.
    """
    if response is None:
        return ""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _extract_json_array(raw_text: str) -> List[Any]:
    """Defensively extract and parse the outermost JSON array from LLM output.

    Reason:
        LLMs frequently wrap JSON in Markdown code fences or add explanatory
        prose around the array. Slicing from the first ``[`` to the last ``]``
        recovers valid JSON arrays without brittle regex fence stripping.

    Args:
        raw_text: Raw text produced by the LLM.

    Returns:
        Parsed Python ``list`` decoded from the extracted JSON array.

    Raises:
        ValueError: If no JSON array bounds exist or the decoded payload is not
            a list.
        json.JSONDecodeError: If the extracted slice is malformed JSON.
    """
    start = raw_text.find("[")
    end = raw_text.rfind("]") + 1
    if start == -1 or end <= start:
        raise ValueError("No JSON array brackets found in LLM response")

    parsed = json.loads(raw_text[start:end])
    if not isinstance(parsed, list):
        raise ValueError("Decoded JSON payload is not a list")
    return parsed


class EcommerceDataGenerator:
    """Synthetic e-commerce CRM data generator using an LLM with deterministic fallbacks.

    Reason:
        Supplies realistic seed/test data for customers, products, support
        tickets, return reasons, and order notes while minimizing API calls via
        in-memory caching and never crashing when LLM access fails.
    """

    def __init__(self, llm: Optional[Any] = None) -> None:
        """Initialize the generator with an optional chat LLM and empty cache.

        Reason:
            Defaults to ``chat_llm(max_tokens=2048)`` so batch JSON outputs fit
            without truncation, while safely tolerating missing LLM
            credentials (falling back to deterministic templates) and allowing
            mock LLMs in tests.

        Args:
            llm: Optional LangChain-compatible chat model exposing ``invoke()``.
                When ``None``, attempts to construct ``chat_llm(max_tokens=2048)``.

        Returns:
            None.
        """
        if llm is not None:
            self.llm = llm
        else:
            try:
                self.llm = chat_llm(max_tokens=2048)
            except Exception as exc:
                logger.warning("chat_llm initialization failed; using template fallbacks: {}", exc)
                self.llm = None

        self._cache: Dict[str, List[Any]] = {}

    def clear_cache(self) -> None:
        """Clear the in-memory generated-data cache.

        Reason:
            Allows callers or test suites to force fresh generation without
            recreating the generator singleton.

        Returns:
            None.
        """
        self._cache.clear()

    def _generate_with_cache(
        self,
        cache_key: str,
        count: int,
        prompt_builder: Callable[[], str],
        normalizer: Callable[[List[Any], int], List[Any]],
        fallback_fn: Callable[[int], List[Any]],
    ) -> List[Any]:
        """Run cached LLM generation with defensive JSON parsing and fallback.

        Reason:
            Consolidates caching, LLM invocation, JSON extraction, exact-count
            enforcement, and graceful fallback into one shared execution path so
            individual ``generate_*`` methods stay concise and consistent.

        Args:
            cache_key: Deterministic key under ``self._cache``.
            count: Exact number of records requested.
            prompt_builder: Zero-arg callable producing the LLM prompt string.
            normalizer: Callable validating/normalizing parsed JSON items and
                padding/slicing to ``count``.
            fallback_fn: Deterministic template generator used when the LLM is
                absent, raises, or returns unusable data.

        Returns:
            List of exactly ``count`` generated items (or ``[]`` when
            ``count <= 0``).
        """
        if count <= 0:
            return []

        if cache_key in self._cache:
            return list(self._cache[cache_key])

        items: Optional[List[Any]] = None
        if self.llm is not None:
            try:
                prompt = prompt_builder()
                response = self.llm.invoke(prompt)
                raw_text = _extract_response_text(response)
                parsed = _extract_json_array(raw_text)
                normalized = normalizer(parsed, count)
                if normalized:
                    items = normalized[:count]
            except Exception as exc:
                logger.warning(
                    "LLM generation failed for '{}'; using deterministic fallback: {}",
                    cache_key,
                    exc,
                )

        if not items:
            items = fallback_fn(count)

        self._cache[cache_key] = list(items)
        return list(items)

    def generate_customers(self, n: int = 10) -> List[Dict[str, Any]]:
        """Generate ``n`` realistic e-commerce customer profiles.

        Reason:
            Seeds the ``customers`` table with diverse names, unique emails,
            phone numbers, preferred support channels, and loyalty tiers.

        Args:
            n: Number of customer records to generate. Defaults to ``10``.

        Returns:
            List of ``n`` customer profile dictionaries.
        """
        def _prompt() -> str:
            return (
                f"Generate {n} realistic e-commerce customer profiles as a JSON array.\n"
                "Each object must contain: full_name, email, phone, "
                "preferred_channel (one of WEB, MOBILE, EMAIL, WHATSAPP), "
                "city, country, tier (STANDARD, GOLD, or PLATINUM).\n"
                "Ensure every email is unique. Return ONLY a JSON array."
            )

        def _normalize(parsed: List[Any], count: int) -> List[Dict[str, Any]]:
            fallback_pool = self._fallback_customers(count)
            seen_emails: set[str] = set()
            results: List[Dict[str, Any]] = []
            for idx, item in enumerate(parsed[:count]):
                if not isinstance(item, dict) or not item.get("full_name"):
                    continue
                base = fallback_pool[idx]
                raw_email = str(item.get("email") or base["email"]).strip().lower()
                if raw_email in seen_emails:
                    local, _, domain = raw_email.partition("@")
                    raw_email = f"{local}+{idx + 1}@{domain or 'example.com'}"
                seen_emails.add(raw_email)
                results.append(
                    {
                        "full_name": str(item["full_name"]).strip(),
                        "email": raw_email,
                        "phone": str(item.get("phone") or base["phone"]).strip(),
                        "preferred_channel": str(
                            item.get("preferred_channel") or base["preferred_channel"]
                        ).upper(),
                        "city": str(item.get("city") or base["city"]).strip(),
                        "country": str(item.get("country") or base["country"]).strip(),
                        "tier": str(item.get("tier") or base["tier"]).upper(),
                    }
                )
            while len(results) < count:
                results.append(fallback_pool[len(results)])
            return results

        return self._generate_with_cache(
            cache_key=f"customers_{n}",
            count=n,
            prompt_builder=_prompt,
            normalizer=_normalize,
            fallback_fn=self._fallback_customers,
        )

    def generate_products(
        self,
        n: int = 10,
        categories: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Generate ``n`` realistic e-commerce products balanced across categories.

        Reason:
            Seeds the ``products`` table and ensures every storefront category
            receives balanced coverage via round-robin assignment
            (``categories[i % len(categories)]``).

        Args:
            n: Number of product records to generate. Defaults to ``10``.
            categories: Optional sequence of category names to distribute
                round-robin across products. Defaults to ``DEFAULT_CATEGORIES``.

        Returns:
            List of ``n`` product dictionaries with unique SKUs, prices, stock
            quantities, and assigned ``category`` names.
        """
        resolved_categories = [
            cat.strip() for cat in (categories or DEFAULT_CATEGORIES) if cat and cat.strip()
        ] or list(DEFAULT_CATEGORIES)

        def _prompt() -> str:
            cats_text = ", ".join(resolved_categories)
            return (
                f"Generate {n} realistic e-commerce products spanning these categories: "
                f"{cats_text}.\n"
                "Return ONLY a JSON array of objects with keys: name, description, "
                "price (positive number), sku (unique uppercase code), "
                "stock_quantity (integer >= 0), attributes (JSON object)."
            )

        def _normalize(parsed: List[Any], count: int) -> List[Dict[str, Any]]:
            fallback_pool = self._fallback_products(count, resolved_categories)
            seen_skus: set[str] = set()
            results: List[Dict[str, Any]] = []
            for idx, item in enumerate(parsed[:count]):
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                base = fallback_pool[idx]
                assigned_category = resolved_categories[idx % len(resolved_categories)]
                sku = str(item.get("sku") or base["sku"]).strip().upper()
                if sku in seen_skus:
                    sku = f"{sku}-{idx + 1:03d}"
                seen_skus.add(sku)
                try:
                    price = max(0.0, round(float(item.get("price", base["price"])), 2))
                except (TypeError, ValueError):
                    price = base["price"]
                try:
                    stock = max(0, int(item.get("stock_quantity", base["stock_quantity"])))
                except (TypeError, ValueError):
                    stock = base["stock_quantity"]
                attrs = item.get("attributes")
                results.append(
                    {
                        "name": str(item["name"]).strip(),
                        "description": str(
                            item.get("description") or base["description"]
                        ).strip(),
                        "category": assigned_category,
                        "price": price,
                        "currency": "USD",
                        "sku": sku,
                        "stock_quantity": stock,
                        "status": "ACTIVE" if stock > 0 else "OUT_OF_STOCK",
                        "attributes": attrs if isinstance(attrs, dict) else dict(base["attributes"]),
                    }
                )
            while len(results) < count:
                results.append(fallback_pool[len(results)])
            return results

        cat_key = "|".join(resolved_categories)
        return self._generate_with_cache(
            cache_key=f"products_{n}_{cat_key}",
            count=n,
            prompt_builder=_prompt,
            normalizer=_normalize,
            fallback_fn=lambda count: self._fallback_products(count, resolved_categories),
        )

    def generate_support_tickets(
        self,
        n: int = 10,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Generate ``n`` realistic e-commerce customer support ticket payloads.

        Reason:
            Provides realistic support case subjects, customer descriptions,
            categories, and priorities for testing ticket routing and CRM tools.

        Args:
            n: Number of support tickets to generate. Defaults to ``10``.
            category: Optional ticket focus category (e.g., ``"DELIVERY"``,
                ``"PAYMENT"``, ``"RETURNS"``).

        Returns:
            List of ``n`` support ticket dictionaries.
        """
        scope = category.strip() if category and category.strip() else "general e-commerce support"

        def _prompt() -> str:
            return (
                f"Generate {n} realistic customer support tickets focused on {scope}.\n"
                "Return ONLY a JSON array of objects with keys: subject, description, "
                "category, priority (LOW, NORMAL, HIGH, or URGENT)."
            )

        def _normalize(parsed: List[Any], count: int) -> List[Dict[str, Any]]:
            fallback_pool = self._fallback_support_tickets(count, category)
            valid_priorities = {"LOW", "NORMAL", "HIGH", "URGENT"}
            results: List[Dict[str, Any]] = []
            for idx, item in enumerate(parsed[:count]):
                if not isinstance(item, dict) or not item.get("subject"):
                    continue
                base = fallback_pool[idx]
                raw_priority = str(item.get("priority") or base["priority"]).strip().upper()
                results.append(
                    {
                        "subject": str(item["subject"]).strip(),
                        "description": str(
                            item.get("description") or base["description"]
                        ).strip(),
                        "category": str(item.get("category") or base["category"]).strip().upper(),
                        "priority": raw_priority if raw_priority in valid_priorities else "NORMAL",
                    }
                )
            while len(results) < count:
                results.append(fallback_pool[len(results)])
            return results

        key_cat = category.strip().lower() if category and category.strip() else "all"
        return self._generate_with_cache(
            cache_key=f"tickets_{key_cat}_{n}",
            count=n,
            prompt_builder=_prompt,
            normalizer=_normalize,
            fallback_fn=lambda count: self._fallback_support_tickets(count, category),
        )

    def generate_return_reasons(
        self,
        n: int = 10,
        category: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Generate ``n`` concise product return/refund reasons and descriptions.

        Reason:
            Produces realistic RMA/return payloads tailored to an optional
            product category for seeding ``return_requests``.

        Args:
            n: Number of return reason payloads to generate. Defaults to ``10``.
            category: Optional product category (e.g., ``"Apparel"``,
                ``"Electronics"``) used to tailor return scenarios.

        Returns:
            List of ``n`` dictionaries containing ``reason`` and ``description``.
        """
        scope = category.strip() if category and category.strip() else "online retail products"

        def _prompt() -> str:
            return (
                f"Generate {n} realistic customer product return reasons for {scope}.\n"
                "Return ONLY a JSON array of objects with keys: "
                "reason (5-10 words), description (1 concise sentence)."
            )

        def _normalize(parsed: List[Any], count: int) -> List[Dict[str, str]]:
            fallback_pool = self._fallback_return_reasons(count, category)
            results: List[Dict[str, str]] = []
            for idx, item in enumerate(parsed[:count]):
                if isinstance(item, dict) and item.get("reason"):
                    base = fallback_pool[idx]
                    results.append(
                        {
                            "reason": str(item["reason"]).strip(),
                            "description": str(
                                item.get("description") or base["description"]
                            ).strip(),
                        }
                    )
                elif isinstance(item, str) and item.strip():
                    results.append(
                        {
                            "reason": item.strip(),
                            "description": fallback_pool[idx]["description"],
                        }
                    )
            while len(results) < count:
                results.append(fallback_pool[len(results)])
            return results

        key_cat = category.strip().lower() if category and category.strip() else "all"
        return self._generate_with_cache(
            cache_key=f"return_reasons_{key_cat}_{n}",
            count=n,
            prompt_builder=_prompt,
            normalizer=_normalize,
            fallback_fn=lambda count: self._fallback_return_reasons(count, category),
        )

    def generate_order_notes(self, n: int = 10) -> List[str]:
        """Generate ``n`` realistic 1-sentence customer checkout/delivery notes.

        Reason:
            Populates ``Order.notes`` with realistic instructions (gift wrap,
            gate codes, fragile care) for testing order retrieval and support
            summarization.

        Args:
            n: Number of order note strings to generate. Defaults to ``10``.

        Returns:
            List of ``n`` order note strings.
        """
        def _prompt() -> str:
            return (
                f"Generate {n} realistic 1-sentence e-commerce customer checkout or "
                "delivery notes (e.g., gift wrap, gate codes, fragile handling).\n"
                "Return ONLY a JSON array of strings."
            )

        def _normalize(parsed: List[Any], count: int) -> List[str]:
            fallback_pool = self._fallback_order_notes(count)
            results: List[str] = []
            for item in parsed[:count]:
                if isinstance(item, str) and item.strip():
                    results.append(item.strip())
                elif isinstance(item, dict) and item.get("note"):
                    results.append(str(item["note"]).strip())
            while len(results) < count:
                results.append(fallback_pool[len(results)])
            return results

        return self._generate_with_cache(
            cache_key=f"order_notes_{n}",
            count=n,
            prompt_builder=_prompt,
            normalizer=_normalize,
            fallback_fn=self._fallback_order_notes,
        )

    @staticmethod
    def _fallback_customers(n: int) -> List[Dict[str, Any]]:
        """Generate ``n`` deterministic customer profiles without an LLM.

        Reason:
            Guarantees valid, unique ``email`` values when ``n`` exceeds the
            built-in template list so database ``UNIQUE`` constraints never fail.

        Args:
            n: Number of fallback customer profiles to produce.

        Returns:
            List of ``n`` customer dictionaries.
        """
        results: List[Dict[str, Any]] = []
        total = len(_FALLBACK_CUSTOMER_TEMPLATES)
        for i in range(n):
            tpl = _FALLBACK_CUSTOMER_TEMPLATES[i % total]
            cycle = i // total
            suffix = f" {cycle + 1}" if cycle > 0 else ""
            email_suffix = f"+{cycle + 1}" if cycle > 0 else ""
            results.append(
                {
                    "full_name": f"{tpl['full_name']}{suffix}",
                    "email": f"{tpl['email_local']}{email_suffix}@example.com",
                    "phone": tpl["phone"],
                    "preferred_channel": tpl["preferred_channel"],
                    "city": tpl["city"],
                    "country": tpl["country"],
                    "tier": tpl["tier"],
                }
            )
        return results

    @staticmethod
    def _fallback_products(
        n: int,
        categories: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Generate ``n`` deterministic product records with round-robin categories.

        Reason:
            Ensures every category receives balanced coverage and every SKU is
            unique even when ``n`` exceeds the built-in product templates.

        Args:
            n: Number of fallback products to produce.
            categories: Optional category names assigned round-robin.

        Returns:
            List of ``n`` product dictionaries.
        """
        resolved_categories = list(categories) if categories else list(DEFAULT_CATEGORIES)
        results: List[Dict[str, Any]] = []
        total = len(_FALLBACK_PRODUCT_TEMPLATES)
        for i in range(n):
            tpl = _FALLBACK_PRODUCT_TEMPLATES[i % total]
            cycle = i // total
            name_suffix = f" (Edition {cycle + 1})" if cycle > 0 else ""
            results.append(
                {
                    "name": f"{tpl['name']}{name_suffix}",
                    "description": tpl["description"],
                    "category": resolved_categories[i % len(resolved_categories)],
                    "price": tpl["price"],
                    "currency": "USD",
                    "sku": f"{tpl['sku_prefix']}-{i + 1:03d}",
                    "stock_quantity": tpl["stock_quantity"],
                    "status": "ACTIVE",
                    "attributes": dict(tpl["attributes"]),
                }
            )
        return results

    @staticmethod
    def _fallback_support_tickets(
        n: int,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Generate ``n`` deterministic support ticket payloads without an LLM.

        Reason:
            Cycles over realistic e-commerce support scenarios and appends
            variant numbers when ``n`` exceeds the template list.

        Args:
            n: Number of fallback tickets to produce.
            category: Optional category override applied to generated tickets.

        Returns:
            List of ``n`` support ticket dictionaries.
        """
        results: List[Dict[str, Any]] = []
        total = len(_FALLBACK_TICKET_TEMPLATES)
        cat_override = category.strip().upper() if category and category.strip() else None
        for i in range(n):
            tpl = _FALLBACK_TICKET_TEMPLATES[i % total]
            cycle = i // total
            suffix = f" (#{cycle + 1})" if cycle > 0 else ""
            results.append(
                {
                    "subject": f"{tpl['subject']}{suffix}",
                    "description": tpl["description"],
                    "category": cat_override or tpl["category"],
                    "priority": tpl["priority"],
                }
            )
        return results

    @staticmethod
    def _fallback_return_reasons(
        n: int,
        category: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Generate ``n`` deterministic product return reasons without an LLM.

        Reason:
            Supplies domain-appropriate return reasons and descriptions even
            when LLM generation is unavailable.

        Args:
            n: Number of fallback return reasons to produce.
            category: Optional product category context appended when provided.

        Returns:
            List of ``n`` dictionaries containing ``reason`` and ``description``.
        """
        results: List[Dict[str, str]] = []
        total = len(_FALLBACK_RETURN_REASON_TEMPLATES)
        cat_label = category.strip() if category and category.strip() else None
        for i in range(n):
            tpl = _FALLBACK_RETURN_REASON_TEMPLATES[i % total]
            cycle = i // total
            prefix = f"[{cat_label}] " if cat_label else ""
            suffix = f" (Case {cycle + 1})" if cycle > 0 else ""
            results.append(
                {
                    "reason": f"{prefix}{tpl['reason']}{suffix}",
                    "description": tpl["description"],
                }
            )
        return results

    @staticmethod
    def _fallback_order_notes(n: int) -> List[str]:
        """Generate ``n`` deterministic checkout/delivery notes without an LLM.

        Reason:
            Cycles over built-in delivery and gift-wrap notes when LLM calls
            are unavailable or fail.

        Args:
            n: Number of order note strings to produce.

        Returns:
            List of ``n`` order note strings.
        """
        results: List[str] = []
        total = len(_FALLBACK_ORDER_NOTES)
        for i in range(n):
            tpl = _FALLBACK_ORDER_NOTES[i % total]
            cycle = i // total
            suffix = f" [Ref {cycle + 1}]" if cycle > 0 else ""
            results.append(f"{tpl}{suffix}")
        return results


def get_data_generator() -> EcommerceDataGenerator:
    """Return the module-level singleton ``EcommerceDataGenerator`` instance.

    Reason:
        Shares one generator instance—and its in-memory ``_cache``—across
        callers in the same process to prevent duplicate LLM API calls.

    Returns:
        Shared ``EcommerceDataGenerator`` singleton instance.
    """
    global _data_generator
    if _data_generator is None:
        _data_generator = EcommerceDataGenerator()
    return _data_generator
