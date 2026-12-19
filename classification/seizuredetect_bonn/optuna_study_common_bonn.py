"""Compatibility entry point for bonn.optimization.common."""

if __package__:
    from .bonn.optimization.common import *  # noqa: F403
else:
    from bonn.optimization.common import *  # noqa: F403
