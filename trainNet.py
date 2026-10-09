"""Public HBCL training entry. Run ``python trainNet.py --help``."""

import argparse
import importlib
import sys

COMMANDS = {
    "pnc-hierarchy": "src.experiments.pnc_hierarchy",
    "classify": "src.analysis.classification",
    "power": "src.hierarchy.learn_power",
    "causal": "src.training.train_causal",
    "export": "src.features.export_features",
    "cluster": "src.hierarchy.learn_hierarchy",
    "assignment": "src.hierarchy.learn_assignment",
    "rhip": "src.training.train_reconstruction",
    "netsim": "src.experiments.netsim",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=COMMANDS)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv[:1])
    remaining = argv[1:]
    return importlib.import_module(COMMANDS[args.stage]).main(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
