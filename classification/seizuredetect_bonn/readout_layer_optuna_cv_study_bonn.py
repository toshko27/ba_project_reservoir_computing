"""Compatibility entry point for bonn.optimization.readout."""

if __package__:
    from .bonn.optimization.readout import main
else:
    from bonn.optimization.readout import main


if __name__ == "__main__":
    main()
