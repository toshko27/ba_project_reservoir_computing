"""Run incart.testing.readout from the experiment directory."""

if __package__:
    from .incart.testing.readout import main
else:
    from incart.testing.readout import main


if __name__ == "__main__":
    main()
