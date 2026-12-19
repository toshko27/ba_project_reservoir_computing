"""Compatibility entry point for bonn.optimization.classical."""

if __package__:
    from .bonn.optimization.classical import main
else:
    from bonn.optimization.classical import main


if __name__ == "__main__":
    main()
