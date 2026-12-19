"""Run incart.testing.classical from the experiment directory."""

if __package__:
    from .incart.testing.classical import main
else:
    from incart.testing.classical import main


if __name__ == "__main__":
    main()
