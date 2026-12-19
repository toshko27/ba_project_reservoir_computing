"""Compatibility entry point for bonn.testing.classical."""

if __package__:
    from .bonn.testing.classical import main
else:
    from bonn.testing.classical import main


if __name__ == "__main__":
    main()
