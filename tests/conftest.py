"""Shared pytest configuration."""

import os

from hypothesis import settings

# CI runners are slower and less predictable than a laptop, so property tests
# get no per-example deadline. Set HYPOTHESIS_PROFILE=thorough to run many
# more examples locally.
settings.register_profile("default", deadline=None)
settings.register_profile("thorough", deadline=None, max_examples=5_000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
