"""Direct and recurrent baselines for the FOCUS source-task experiments."""

from .registry import VariantSpec, get_variant, list_variants

__all__ = ["VariantSpec", "get_variant", "list_variants"]
