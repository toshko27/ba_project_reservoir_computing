"""Compatibility entry point for bonn.testing.readout."""

if __package__:
    from .bonn.testing.readout import main
else:
    from bonn.testing.readout import main


if __name__ == "__main__":
    main()
