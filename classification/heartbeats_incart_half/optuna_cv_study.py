"""Run incart.optimization.quantum from the experiment directory."""

if __package__:
    from .incart.optimization.quantum import main
else:
    from incart.optimization.quantum import main


if __name__ == "__main__":
    main()
