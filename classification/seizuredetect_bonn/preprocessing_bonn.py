"""Compatibility entry point for bonn.data."""

if __package__:
    from .bonn.data import main
else:
    from bonn.data import main


if __name__ == "__main__":
    main()
