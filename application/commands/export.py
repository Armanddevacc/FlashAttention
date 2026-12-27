"""Turn a Lightning checkpoint of ours into a plain weight file: python -m application export <ckpt> <out>."""

from pathlib import Path

from application.network import export_weights


def add_arguments(parser):
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)


def run(args):
    export_weights(args.checkpoint, args.output)
