"""Compatibility entry point for bonn.optimization.runner."""

if __package__:
    from .bonn.optimization.runner import main
else:
    from bonn.optimization.runner import main


if __name__ == "__main__":
    main()
