"""Run incart.preprocessing from the experiment directory."""

if __package__:
    from .incart.preprocessing import main
else:
    from incart.preprocessing import main


if __name__ == "__main__":
    main()
