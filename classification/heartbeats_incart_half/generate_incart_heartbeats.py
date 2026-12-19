"""Run incart.generate from the experiment directory."""

if __package__:
    from .incart.generate import generate
else:
    from incart.generate import generate


if __name__ == "__main__":
    generate()
