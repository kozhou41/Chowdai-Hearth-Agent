"""Experiment A: train independent EOT value from R1 on B's aligned pairs."""

from . import train_joint_b as joint


def main(argv=None):
    return joint.main(argv, value_only=True)


if __name__ == "__main__":
    main()
