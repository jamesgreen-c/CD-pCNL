"""Smooth the paths at known parameters."""
from experiments.network_sde.inference import experiment
from experiments.utils import get_parser, run


if __name__ == "__main__":
    parser = get_parser("state_smoothing")
    run(parser.parse_args(), experiment)
