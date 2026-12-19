"""Compatibility entry point for bonn.testing.quantum."""

if __package__:
    from .bonn.testing.quantum import main
else:
    from bonn.testing.quantum import main


if __name__ == "__main__":
    main()
