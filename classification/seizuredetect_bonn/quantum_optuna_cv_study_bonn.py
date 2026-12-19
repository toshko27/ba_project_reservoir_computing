"""Compatibility entry point for bonn.optimization.quantum."""

if __package__:
    from .bonn.optimization.quantum import main
else:
    from bonn.optimization.quantum import main


if __name__ == "__main__":
    main()
