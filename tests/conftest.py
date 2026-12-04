"""Shared pytest configuration."""

from hypothesis import settings

# CI runners are slower and less predictable than a laptop, so property tests
# get no per-example deadline. The example count stays at the default.
settings.register_profile("default", deadline=None)
settings.load_profile("default")
