"""Compatibility entry point for bonn.testing.common."""

if __package__:
    from .bonn.testing.common import *  # noqa: F403
else:
    from bonn.testing.common import *  # noqa: F403
