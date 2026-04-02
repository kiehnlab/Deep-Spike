import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spikeinterface as si
import spikeinterface.comparison as sc
import spikeinterface.extractors as se
import spikeinterface.preprocessing as sp
import spikeinterface.widgets as sw
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from deepspike.clustering import (
    draw_clustering,
    make_clusters,
    reduce_dimension,
    reduce_dimension_VAE,
)
from deepspike.dataset import spikeData
from deepspike.models import AE, VAE
from deepspike.preprocess import preprocess, thresholdEvents


def load_config(path):
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def save_config_snapshot(config, out_dir):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _to_numpy(array_like):
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


def _sorted_values_and_index(values):
    if isinstance(values, torch.Tensor):
        sorted_values, sort_index = values.sort()
        return sorted_values.detach().cpu().numpy(), sort_index.detach().cpu().numpy()
    values_np = np.asarray(values)
    sort_index = np.argsort(values_np)
    return values_np[sort_index], sort_index


def encode_func(config, threshold_s, device):
    cache_path = config.get("cache_path") or (config["data"].split(".")[0] + ".pt")
    if os.path.exists(cache_path) and not config["reprocess"]:
        sig, events, eventIdx, eventSeq, fs = torch.load(cache_path)
    else:
        print("Loading and preprocessing", config["data"].split("/")[-1])
        sig, events, eventIdx, eventSeq, fs = preprocess(
            config["data"], config["cutoff"], config["poff"], config["noff"], config["denoise"]
        )
        torch.save((sig, events, eventIdx, eventSeq, fs), cache_path)

    flattened_events = events.flatten()
    median_events = torch.median(flattened_events)
    abs_deviation = torch.abs(events.flatten() - median_events)
    mad = abs_deviation.median()
    sigma = 1.4826 * mad
    if config["thresh"] > 0:
        thresholds = [config["thresh"]]
    else:
        thresholds = np.arange(median_events, 1, threshold_s * sigma)

    all_emb = []
    all_evId = []
    all_xdata = []
    model_name = config["model"]
    if model_name is None:
        model_name = (
            "models/model_H_"
            + repr(config["hidden"])
            + "L_"
            + repr(config["latent"])
            + "_T"
            + repr(config["thresh"])[2:]
            + "_CAE.pt"
        )

    num_events = []
    for t in thresholds:
        posEventIdx = thresholdEvents(events, t)
        num_events.append(len(eventIdx[posEventIdx]))

    num_events = np.array(num_events)
    thresholds = thresholds[num_events > 0]
    thresholds = thresholds[np.where(np.diff(num_events) < 0)[0][1] :]
    thresholds = thresholds[: len(thresholds) // 2 + 1][::-1]

    evClsLabel = np.zeros(len(eventIdx), dtype=int)
    tIdx = 1

    for thresh in thresholds:
        dataset = spikeData(
            data=events,
            mask=config["mask"],
            event_index=eventSeq,
            jigsaw=config["jigsaw"],
            shuffle=config["shuffle"],
            evMask=evClsLabel,
            thresh=thresh,
        )

        N = len(dataset)
        if N == 0:
            print("Zero events found at %.2f threshold" % thresh)
            break
        if N > 100:
            B = config["batch"]
            nIp = dataset[0][0].shape[-1]
            if "VAE" in model_name:
                model = VAE(nIp=nIp, nhid=config["hidden"], latent_dim=config["latent"])
            else:
                model = AE(nIp=nIp, nhid=config["hidden"], latent_dim=config["latent"])

            model.load_state_dict(torch.load(config["model"], map_location=device))

            for loader in [DataLoader(dataset, batch_size=B, shuffle=False)]:
                if "VAE" in model_name:
                    embeddings, xData, eventId = reduce_dimension_VAE(model, loader, device)
                else:
                    embeddings, xData, eventId = reduce_dimension(model, loader, device)

                cls_labels, clusters, counts = make_clusters(embeddings, method="kmeans", nClus=2)
                cls_labels += tIdx
                clusters += tIdx
                evClsLabel[eventId] = cls_labels
                evClsLabel[evClsLabel == clusters[-1]] = 0

                if thresh == thresholds[-1]:
                    all_emb.append(embeddings)
                    all_evId.append(eventId)
                    all_xdata.append(xData)
                else:
                    all_emb.append(embeddings[cls_labels != clusters[-1]])
                    all_evId.append(eventId[cls_labels != clusters[-1]])
                    all_xdata.append(xData[cls_labels != clusters[-1]])

                events[evClsLabel > 0] = 0
                tIdx += len(clusters)

    all_emb = torch.cat(all_emb, axis=0)
    all_xdata = np.concatenate(all_xdata, axis=0)
    all_evId = np.concatenate(all_evId, axis=0)
    all_evSeq = eventIdx[all_evId]

    return all_emb, all_xdata, all_evSeq, fs


def output_df(config, fs, embeddings, all_xdata, all_evSeq, cls_labels):
    nClus = np.unique(cls_labels)
    tmplt = np.zeros((len(nClus), config["noff"] + config["poff"]))
    cIdx = 0

    for c in nClus:
        locData = all_xdata[cls_labels == c]
        if len(locData) > 10:
            tmplt[cIdx] = locData[np.random.permutation(len(locData))[: int(0.1 * len(locData))]].mean(0)
        else:
            tmplt[cIdx] = locData.mean(0)
        cIdx += 1

    tmplt = tmplt[:, tmplt.shape[0] // 4 : -tmplt.shape[0] // 4]
    df = pd.DataFrame(columns=["peak_id", "emb_x", "emb_y", "cluster"], index=np.arange(len(all_evSeq)))

    embeddings = _to_numpy(embeddings)
    cls_labels = _to_numpy(cls_labels)
    peak_ids, sort_index = _sorted_values_and_index(all_evSeq)

    df["cluster"] = cls_labels[sort_index]
    df["emb_x"] = embeddings[sort_index, 0]
    df["emb_y"] = embeddings[sort_index, 1]
    df["peak_id"] = peak_ids
    df["time_ms"] = df["peak_id"] / fs * 1000
    return df


def compare_sorters_vivo(config, df):
    recording = se.read_tdt(config["data"], stream_name="b'Wav1'")
    fs = recording.get_sampling_frequency()
    manual_res = pd.read_csv(
        config["res"],
        delimiter=",",
        skiprows=2,
        usecols=[0, 2],
        names=["time", "cluster"],
        header=None,
    )
    manual_res["time_frames"] = round(manual_res["time"] * fs)
    manual_res = manual_res[manual_res["cluster"] != 0]
    print(recording)
    print(f"Number of channels = {len(recording.get_channel_ids())}")
    print(f"Sampling frequency = {recording.get_sampling_frequency()} Hz")
    print(f"Number of segments= {recording.get_num_segments()}")
    print(f"Number of timepoints in seg0= {recording.get_num_frames(segment_index=0)}")
    from probeinterface import generate_linear_probe

    probe = generate_linear_probe(num_elec=1, ypitch=20, contact_shapes="circle", contact_shape_params={"radius": 6})
    probe.set_device_channel_indices(np.arange(1))

    recording = recording.set_probe(probe)
    recording_f = sp.bandpass_filter(recording, freq_min=300, freq_max=5000)
    sorting_true = si.NumpySorting.from_times_labels(manual_res["time_frames"].values, manual_res["cluster"].values, fs)
    sorting_true.register_recording(recording_f)
    sorting_deep = si.NumpySorting.from_times_labels(df["peak_id"].values, df["cluster"].values.astype(int), fs)
    sorting_deep.register_recording(recording_f)

    comp = sc.compare_sorter_to_ground_truth(
        sorting_true,
        sorting_deep,
        exhaustive_gt=True,
        delta_time=10,
        match_mode="best",
    )
    sw.plot_agreement_matrix(comp, ordered=True, backend="matplotlib", figtitle="Agreement matrix")
    perf = comp.get_performance()

    try:
        comp.get_confusion_matrix()
        sw.plot_confusion_matrix(comp, backend="matplotlib", figtitle="Confusion matrix")
    except Exception:
        print("confusion matrix failed")
    finally:
        comp.print_performance()
        comp.print_summary()

    return sorting_true, sorting_deep, recording_f, perf, comp


def preprocess_to_file(config, out_path=None):
    sig, events, eventIdx, eventSeq, fs = preprocess(
        config["data"], config["cutoff"], config["poff"], config["noff"], config["denoise"]
    )
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save((sig, events, eventIdx, eventSeq, fs), out_path)
    return sig, events, eventIdx, eventSeq, fs


def save_embedding_artifacts(out_dir, config, embeddings, xdata, event_seq, fs):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, out_path)
    np.savez(
        out_path / "embeddings.npz",
        embeddings=_to_numpy(embeddings),
        xdata=_to_numpy(xdata),
        event_seq=_to_numpy(event_seq),
        fs=np.array([fs if fs is not None else np.nan], dtype=float),
    )
    summary = {
        "n_events": int(len(event_seq)),
        "embedding_dim": int(_to_numpy(embeddings).shape[-1]),
        "fs": None if fs is None else float(fs),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path / "embeddings.npz"


def sort_embeddings(config, embeddings, xdata, event_seq, fs, cluster_method=None, automated=None, out_dir=None):
    cluster_method = cluster_method or config.get("cluster_method", "gmm")
    automated = automated if automated is not None else config.get("cluster_automated")
    n_clusters = int(config.get("clusters", 8))
    cls_labels, clusters, counts = make_clusters(
        _to_numpy(embeddings),
        nClus=n_clusters,
        method=cluster_method,
        automated=automated,
    )
    cls_labels, clusters, counts, ordClsLabels, projected = draw_clustering(
        xdata,
        _to_numpy(embeddings),
        cls_labels,
        method=config.get("visualization_method", "pca"),
        draw=False,
    )
    df = output_df(config, fs, projected, xdata, event_seq, cls_labels)

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path / "pred.csv", index=False, float_format="%.4f")
        np.savez(
            out_path / "predictions.npz",
            cls_labels=cls_labels,
            clusters=clusters,
            counts=counts,
            embeddings=_to_numpy(projected),
            event_seq=_to_numpy(event_seq),
        )
        summary = {
            "cluster_method": cluster_method,
            "cluster_automated": automated,
            "n_clusters": int(len(np.unique(cls_labels))),
            "counts": [int(x) for x in np.asarray(counts).tolist()],
        }
        (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return df, cls_labels, clusters, counts, projected


def compare_from_df(config, df, out_dir=None):
    sorting_true, sorting_deep, recording_f, perf, comp = compare_sorters_vivo(config, df)
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if hasattr(perf, "to_csv"):
            perf.to_csv(out_path / "performance.csv")
        plt.savefig(out_path / "comparison.png", dpi=200)
    return sorting_true, sorting_deep, recording_f, perf, comp


def run_pipeline(config, threshold_s=6, device=None, out_dir=None, do_compare=False):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(out_dir or config.get("output") or "runs/default")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, run_dir)

    preprocess_cache = run_dir / "preprocessed.pt"
    runtime_config = dict(config)
    runtime_config["cache_path"] = str(preprocess_cache)
    if not preprocess_cache.exists() or config.get("reprocess", False):
        preprocess_to_file(runtime_config, preprocess_cache)

    embeddings, xdata, event_seq, fs = encode_func(config=runtime_config, threshold_s=threshold_s, device=device)
    save_embedding_artifacts(run_dir, runtime_config, embeddings, xdata, event_seq, fs)
    df, cls_labels, clusters, counts, projected = sort_embeddings(
        runtime_config,
        embeddings,
        xdata,
        event_seq,
        fs,
        cluster_method=runtime_config.get("cluster_method", "gmm"),
        automated=runtime_config.get("cluster_automated"),
        out_dir=run_dir,
    )
    if do_compare and runtime_config.get("res"):
        compare_from_df(runtime_config, df, run_dir / "comparison")
    return {
        "run_dir": str(run_dir),
        "pred_csv": str(run_dir / "pred.csv"),
        "embeddings": str(run_dir / "embeddings.npz"),
    }


def train_VAE(model, train_loader, valid_loader, optimizer, device, max_epoch=50, figure_path=None):
    trLoss = []
    vlLoss = []

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-5,
        last_epoch=-1,
    )
    iters = len(train_loader)
    for epoch in range(max_epoch):
        epLoss = 0
        model.train()
        for i, val in enumerate(tqdm(train_loader)):
            x, xIp, _ = val
            x, xIp = x.to(device), xIp.to(device)
            xHat, mean, log_var = model(x)
            loss = model.loss_function(xHat, xIp, mean, log_var)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step(epoch + i / iters)
            epLoss += loss.item()

        trLoss.append(epLoss / len(train_loader))

        epLoss = 0
        model.eval()
        with torch.no_grad():
            for x, xIp, _ in valid_loader:
                x, xIp = x.to(device), xIp.to(device)
                xHat, mean, log_var = model(x)
                loss = model.loss_function(xHat, xIp, mean, log_var)
                epLoss += loss.item()

        val_loss = epLoss / len(valid_loader)
        vlLoss.append(val_loss)
        print("Epoch: %03d, Tr. Loss: %.6f, Vl.Loss: %.6f" % (epoch, trLoss[-1], vlLoss[-1]))

    if figure_path is not None:
        plt.clf()
        plt.plot(trLoss, label="training")
        plt.plot(vlLoss, label="validation")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figure_path, dpi=300)

    return model, trLoss, vlLoss


def train_foundation_model(config, out_dir=None, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path = Path(out_dir or config.get("output") or "runs/foundation_train")
    out_path.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, out_path)

    model_name = config.get("model")
    if model_name is None:
        model_name = f"model_H_{config['hidden']}L_{config['latent']}_VAE"
    if config.get("shuffle"):
        model_name += "_shuffle"
    elif config.get("mask"):
        model_name += "_mask"
    elif config.get("jigsaw"):
        model_name += "_jigsaw"

    events = torch.load(config["data"]).squeeze()
    events = events[[(events.max(-1)[0] <= 1.0)]].unsqueeze(1).unsqueeze(1)
    posEventIdx = thresholdEvents(events, config["thresh"])
    N = len(events[posEventIdx])
    print("Found %d events at %.4f threshold" % (len(events[posEventIdx]), config["thresh"]))

    evClsLabel = np.zeros(len(events), dtype=int)
    eventSeq = np.arange(len(events), dtype=int)
    dataset = spikeData(
        data=events,
        evMask=evClsLabel,
        mask=config["mask"],
        event_index=eventSeq,
        jigsaw=config["jigsaw"],
        shuffle=config["shuffle"],
        thresh=config["thresh"],
    )

    nTrain = int(0.8 * N)
    train_set = Subset(dataset, list(range(nTrain)))
    valid_set = Subset(dataset, list(range(nTrain, N)))

    train_loader = DataLoader(train_set, batch_size=config["batch"], shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=config["batch"], shuffle=False)

    nIp = int(config.get("ip_dim", config["poff"] + config["noff"]))
    model = VAE(nIp=nIp, nhid=config["hidden"], latent_dim=config["latent"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    if config.get("retrain") and config.get("model"):
        model.load_state_dict(torch.load(config["model"], map_location=device))

    model, train_loss, val_loss = train_VAE(
        model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        optimizer=optimizer,
        device=device,
        max_epoch=config["epochs"],
        figure_path=out_path / "loss_curve.pdf",
    )

    checkpoint_path = out_path / f"{Path(model_name).stem}.pt"
    torch.save(model.state_dict(), checkpoint_path)
    history = {"train_loss": train_loss, "val_loss": val_loss}
    (out_path / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return checkpoint_path


__all__ = [
    "load_config",
    "save_config_snapshot",
    "encode_func",
    "output_df",
    "compare_sorters_vivo",
    "preprocess_to_file",
    "save_embedding_artifacts",
    "sort_embeddings",
    "compare_from_df",
    "run_pipeline",
    "train_VAE",
    "train_foundation_model",
]
