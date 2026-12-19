"""Run the historical INCART classical evaluation grid."""

if __package__:
    from .incart.testing.runner import main
else:
    from incart.testing.runner import main


if __name__ == "__main__":
    main("classical")
