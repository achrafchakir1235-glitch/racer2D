"""Vehicle category registry.

Loads every module listed in CATEGORY_ORDER that defines a non-empty `SPEC`
dictionary, while tracking empty placeholders separately.
"""

import importlib

CATEGORY_ORDER = (
    "f1",
    "gt3",
    "prototype",
    "indycar",
    "nascar",
    "motogp",
)


def _load_categories():
    active = {}
    placeholders = []
    for name in CATEGORY_ORDER:
        try:
            mod = importlib.import_module(f".{name}", __name__)
        except ImportError:
            placeholders.append(name)
            continue
        spec = getattr(mod, "SPEC", None)
        if isinstance(spec, dict) and spec:
            active[spec.get("id", name)] = spec
        else:
            placeholders.append(name)
    return active, tuple(placeholders)


CATEGORIES, PLACEHOLDERS = _load_categories()


def get_category(cat_id, default="f1"):
    """Return the SPEC dict for `cat_id`, falling back cleanly if unavailable."""
    if cat_id in CATEGORIES:
        return CATEGORIES[cat_id]
    if default in CATEGORIES:
        return CATEGORIES[default]
    return next(iter(CATEGORIES.values()))


def list_categories():
    """Return active (id, display_name) pairs in canonical order."""
    return [(cid, spec["name"]) for cid, spec in CATEGORIES.items()]


__all__ = [
    "CATEGORIES",
    "CATEGORY_ORDER",
    "PLACEHOLDERS",
    "get_category",
    "list_categories",
]