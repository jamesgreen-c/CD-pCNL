"""Estimate drift and diffusion on the known graph."""
from experiments.network_sde.inference import experiment
from experiments.utils import get_parser, run


if __name__ == "__main__":
    parser = get_parser("parameter_estimation")
    run(parser.parse_args(), experiment)
