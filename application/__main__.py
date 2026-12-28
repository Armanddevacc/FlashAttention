"""python -m application <command> ... (run from the repository root, see README.md)."""

import argparse
import importlib
import sys

COMMANDS = {
    "smoke": "phase 0: does everything run on this machine?",
    "latency": "phase 1: latency, memory and attention share by model, resolution, attention",
    "evaluate": "phase 2: IoU per class on Cityscapes val by resolution",
    "equivalence": "phase 3: accuracy of each fused attention at our sequence lengths",
    "temporal": "plan B: attention over T frames, memory and latency",
    "prepare_data": "phase 6: zip the extracted Cityscapes folders for training",
    "calibrate": "phase 6: measure training speed, deduce the number of epochs",
    "train": "phase 6: fine-tune EoMT-S or B on Cityscapes",
    "export": "Lightning checkpoint -> plain weight file",
    "predictions": "segmentations of a few images, per attention and resolution",
    "demo": "side-by-side video at each attention's maximal resolution",
    "report": "tables and figures from the results",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m application")
    sub = parser.add_subparsers(dest="command", required=True)
    modules = {}
    for name, help_text in COMMANDS.items():
        modules[name] = importlib.import_module(f"application.commands.{name}")
        modules[name].add_arguments(sub.add_parser(name, help=help_text, description=help_text))
    args = parser.parse_args(argv)
    modules[args.command].run(args)


if __name__ == "__main__":
    sys.exit(main())
