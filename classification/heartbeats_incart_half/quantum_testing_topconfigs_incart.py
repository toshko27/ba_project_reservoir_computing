"""Run incart.testing.quantum from the experiment directory."""

if __package__:
    from .incart.testing.quantum import main
else:
    from incart.testing.quantum import main


if __name__ == "__main__":
    main()
