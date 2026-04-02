import argparse
import json
from pathlib import Path


def _resolve_device(device_name):
    import torch

    requested = (device_name or "auto").strip().lower()
    if requested in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _load_runtime_config(args):
    from deepspike.pipeline import load_config

    config = load_config(args.config)
    if getattr(args, "data", None):
        config["data"] = args.data
    if getattr(args, "model", None):
        config["model"] = args.model
    if getattr(args, "output", None):
        config["output"] = args.output
    return config


def _save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def cmd_preprocess(args):
    from deepspike.pipeline import preprocess_to_file, save_config_snapshot

    config = _load_runtime_config(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, out_dir)
    preprocess_to_file(config, out_dir / "preprocessed.pt")
    return str(out_dir / "preprocessed.pt")


def cmd_encode(args):
    from deepspike.pipeline import encode_func, save_embedding_artifacts

    config = _load_runtime_config(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    config["cache_path"] = str(out_dir / "preprocessed.pt")
    device = _resolve_device(args.device)
    embeddings, xdata, event_seq, fs = encode_func(
        config=config,
        threshold_s=float(args.threshold_step),
        device=device,
    )
    out_file = save_embedding_artifacts(out_dir, config, embeddings, xdata, event_seq, fs)
    return str(out_file)


def cmd_sort(args):
    import numpy as np

    from deepspike.pipeline import sort_embeddings

    config = _load_runtime_config(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    embeddings_npz = np.load(args.embeddings)
    embeddings = embeddings_npz["embeddings"]
    xdata = embeddings_npz["xdata"]
    event_seq = embeddings_npz["event_seq"]
    fs_arr = embeddings_npz["fs"]
    fs = None if np.isnan(fs_arr[0]) else float(fs_arr[0])
    df, cls_labels, clusters, counts, projected = sort_embeddings(
        config,
        embeddings,
        xdata,
        event_seq,
        fs,
        cluster_method=args.cluster_method,
        automated=args.automated,
        out_dir=out_dir,
    )
    return str(out_dir / "pred.csv")


def cmd_compare(args):
    import pandas as pd

    from deepspike.pipeline import compare_from_df

    config = _load_runtime_config(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.pred_csv)
    compare_from_df(config, df, out_dir=out_dir)
    return str(out_dir)


def cmd_run(args):
    from deepspike.pipeline import run_pipeline

    config = _load_runtime_config(args)
    if args.cluster_method:
        config["cluster_method"] = args.cluster_method
    if args.automated:
        config["cluster_automated"] = args.automated
    result = run_pipeline(
        config,
        threshold_s=float(args.threshold_step),
        device=_resolve_device(args.device),
        out_dir=args.output,
        do_compare=bool(args.compare),
    )
    _save_json(Path(args.output) / "run_result.json", result)
    return str(Path(args.output) / "run_result.json")


def cmd_train_foundation(args):
    from deepspike.pipeline import train_foundation_model

    config = _load_runtime_config(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = train_foundation_model(
        config,
        out_dir=out_dir,
        device=_resolve_device(args.device),
    )
    return str(checkpoint_path)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="deepspike",
        description="DeepSpike release CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_parser = subparsers.add_parser("preprocess", help="Run preprocessing and save cached tensors")
    preprocess_parser.add_argument("--config", required=True)
    preprocess_parser.add_argument("--output", required=True)
    preprocess_parser.add_argument("--data", default="")
    preprocess_parser.add_argument("--model", default="")
    preprocess_parser.set_defaults(func=cmd_preprocess)

    encode_parser = subparsers.add_parser("encode", help="Extract embeddings using the pretrained model")
    encode_parser.add_argument("--config", required=True)
    encode_parser.add_argument("--output", required=True)
    encode_parser.add_argument("--data", default="")
    encode_parser.add_argument("--model", default="")
    encode_parser.add_argument("--device", default="auto")
    encode_parser.add_argument("--threshold-step", type=float, default=6.0)
    encode_parser.set_defaults(func=cmd_encode)

    sort_parser = subparsers.add_parser("sort", help="Cluster saved embeddings and export predictions")
    sort_parser.add_argument("--config", required=True)
    sort_parser.add_argument("--embeddings", required=True)
    sort_parser.add_argument("--output", required=True)
    sort_parser.add_argument("--data", default="")
    sort_parser.add_argument("--model", default="")
    sort_parser.add_argument("--cluster-method", default="")
    sort_parser.add_argument("--automated", default="")
    sort_parser.set_defaults(func=cmd_sort)

    compare_parser = subparsers.add_parser("compare", help="Compare predicted labels against manual results")
    compare_parser.add_argument("--config", required=True)
    compare_parser.add_argument("--pred-csv", required=True)
    compare_parser.add_argument("--output", required=True)
    compare_parser.add_argument("--data", default="")
    compare_parser.add_argument("--model", default="")
    compare_parser.set_defaults(func=cmd_compare)

    run_parser = subparsers.add_parser("run", help="Run preprocess, encode, sort, and optional compare")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--output", required=True)
    run_parser.add_argument("--data", default="")
    run_parser.add_argument("--model", default="")
    run_parser.add_argument("--device", default="auto")
    run_parser.add_argument("--threshold-step", type=float, default=6.0)
    run_parser.add_argument("--cluster-method", default="")
    run_parser.add_argument("--automated", default="")
    run_parser.add_argument("--compare", action="store_true")
    run_parser.set_defaults(func=cmd_run)

    train_parser = subparsers.add_parser("train-foundation", help="Run the foundation-model training flow")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--data", default="")
    train_parser.add_argument("--model", default="")
    train_parser.add_argument("--device", default="auto")
    train_parser.set_defaults(func=cmd_train_foundation)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    if result is not None:
        print(result)
    return 0
