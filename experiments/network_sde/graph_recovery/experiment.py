"""Recover the directed graph and refit its parameters."""
from experiments.network_sde.inference import experiment
from experiments.utils import get_parser, run


if __name__ == "__main__":
    parser = get_parser("graph_recovery")
    run(parser.parse_args(), experiment)
