"""Hypothesis profiles for the property tests.

* ``default`` - small and fast, used by the plain ``pytest`` run;
* ``ci`` - 500 examples per test, used by the CI property job;
* ``deep`` - 2,000 examples, for a long local soak.

Pick one with ``HYPOTHESIS_PROFILE=ci pytest tests/property``.
"""

import os

from hypothesis import HealthCheck, settings

_common = dict(deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large,
                                                     HealthCheck.filter_too_much], print_blob=True)
settings.register_profile("default", max_examples=100, stateful_step_count=40, **_common)
settings.register_profile("ci", max_examples=500, stateful_step_count=50, **_common)
settings.register_profile("deep", max_examples=2000, stateful_step_count=80, **_common)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
