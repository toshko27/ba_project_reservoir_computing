"""Run incart.measurements from the experiment directory."""

if __package__:
    from .incart.measurements import cli
else:
    from incart.measurements import cli


if __name__ == "__main__":
    cli()
