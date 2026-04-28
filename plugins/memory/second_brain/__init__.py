"""Second Brain memory provider plugin."""

from .provider import SecondBrainProvider


def register(ctx):
    """Plugin entry point — called by the plugin discovery system."""
    ctx.register_memory_provider(SecondBrainProvider())
