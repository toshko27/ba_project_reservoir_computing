"""Compatibility entry point for bonn.testing.runner."""

if __package__:
    from .bonn.testing.runner import main
else:
    from bonn.testing.runner import main


if __name__ == "__main__":
    main()
