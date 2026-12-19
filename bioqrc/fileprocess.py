import hashlib
import json
import os
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import numpy as np


def get_hp_hash(hyperparams, hash_len: int):
    hp_string = json.dumps(hyperparams, sort_keys=True)
    return hashlib.sha256(hp_string.encode()).hexdigest()[:hash_len]


def save_pred_traj(
    pred_traj,
    timeline,
    hyperparams,
    out_dir_name: str,
    prefix: str = "pred_traj",
    model: str = "qrc",
    hash_len: int = 8,
):
    """Saves the predicted trajectory and its corresponding timeline to a .npz file, along with a
    JSON file containing the hyperparameters used for the prediction.
    Args:
        pred_traj: The predicted trajectory to be saved.
        timeline: The corresponding timeline for the predicted trajectory.
        hyperparams: Dictionary of hyperparameters used for the prediction, which will be saved in a
            JSON file.
        out_dir_name: Name of the output directory where the files will be saved.
        prefix: Prefix for the file names (default is "pred_traj").
        model: Model name to include in the file naming (default is "qrc").
        hash_len: Length of the hash to use for identifying the configuration (default is 8).
    Returns:
        None
    """

    out_dir = Path(out_dir_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    hp_hash = get_hp_hash(hyperparams=hyperparams, hash_len=hash_len)

    base = f"{prefix}_{model}_{hp_hash}"
    traj_path = out_dir / f"{base}.npz"
    config_path = out_dir / f"config_{base}.json"

    if traj_path.exists():
        print(f"Hyperparameters:\n{hyperparams}")
        backup_path = out_dir / f"{base}_last.npz"
        np.savez(backup_path, traj=pred_traj, times=timeline)
        raise FileExistsError(f"{traj_path} already exists!")

    np.savez(traj_path, traj=pred_traj, times=timeline)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(hyperparams, f, indent=2, sort_keys=True, ensure_ascii=False)

    return None


def get_pred_traj(
    hyperparams,
    relativ_path: str,
    prefix: str = "pred_traj",
    model: str = "qrc",
    hash_len: int = 8,
):
    """Retrieves the predicted trajectory and its corresponding timeline for a given set of hyperparameters.
    Args:
        hyperparams: Dictionary of hyperparameters to identify the predicted trajectory.
        relativ_path: Relative path to the directory containing the predicted trajectory files.
        prefix: Prefix for the predicted trajectory files (default is "pred_traj").
        model: Model name to include in the file naming (default is "qrc").
        hash_len: Length of the hash to use for identifying the configuration (default is 8).
    Returns:
        Tuple containing the predicted trajectory and its corresponding timeline.
    """
    cwd = os.getcwd()
    file_dir = Path(cwd + relativ_path)

    hp_hash = get_hp_hash(hyperparams=hyperparams, hash_len=hash_len)
    base = f"{prefix}_{model}_{hp_hash}.npz"
    file_path = file_dir / f"{base}"

    file = np.load(file=file_path)
    pred = file["traj"]
    timeline = file["times"]
    return pred, timeline


def get_config_data(
    hyperparams,
    relativ_path: str,
    prefix: str = "pred_traj",
    model: str = "qrc",
    hash_len: int = 8,
):
    """Retrieves the configuration data for a given set of hyperparameters.
    Args:
        hyperparams: Dictionary of hyperparameters to identify the configuration.
        relativ_path: Relative path to the directory containing the configuration files.
        prefix: Prefix for the configuration files (default is "pred_traj").
        model: Model name to include in the file naming (default is "qrc").
        hash_len: Length of the hash to use for identifying the configuration (default is 8).
    Returns:
        Dictionary containing the configuration data.
    """
    cwd = os.getcwd()
    file_dir = Path(cwd + relativ_path)

    hp_hash = get_hp_hash(hyperparams=hyperparams, hash_len=hash_len)
    base = f"config_{prefix}_{model}_{hp_hash}.json"
    file_path = file_dir / f"{base}"

    with open(file_path, encoding="utf-8") as file:
        data = json.load(file)
    return data


def parse_header_ecg(record_path: Path):
    """Parses the header file of an ECG record to extract metadata such as record name, number of
    signals, etc."""
    lines = record_path.read_text().strip().splitlines()
    # The first line contains the record name, number of signals, sampling frequency, and number
    # of samples.
    record_name, n_sig, fs, n_samples = lines[0].split()[:4]
    # The next n_sig lines contain the file name, format, gain, and name of each signal.
    channels = []
    for line in lines[1 : 1 + int(n_sig)]:
        parts = line.split()
        gain_text = parts[2]
        gain_value, _, units = gain_text.partition("/")
        channels.append(
            {
                "file_name": parts[0],
                "fmt": parts[1],
                "gain": float(gain_value),
                "units": units or "adu",
                "name": parts[-1],
            }
        )

    return {
        "record_name": record_name,
        "n_sig": int(n_sig),
        "fs": float(fs),
        "n_samples": int(n_samples),
        "channels": channels,
    }


def load_record_ecg(record_name: str, data_dir: Path):
    """Loads an ECG record by parsing its header and reading the corresponding signal data from
    the .dat file. The signal data is converted from ADU to mV using the gain values from the
    header, and a time array is created based on the number of samples and the sampling frequency.
    Args:
        record_name: Name of the ECG record to be loaded (without file extension).
        data_dir: Path to the directory containing the ECG record files.
    Returns:
        Tuple containing the header information, time array, raw signal data, and signal data in m"""
    header = parse_header_ecg(data_dir / f"{record_name}.hea")
    dat_path = data_dir / header["channels"][0]["file_name"]
    # Read the raw signal data from the .dat file as 16-bit signed integers.
    raw = np.fromfile(dat_path, dtype="<i2")
    signal = raw.reshape(-1, header["n_sig"])
    # Convert the signal from ADU to mV using the gain values from the header.
    gains = np.array([channel["gain"] for channel in header["channels"]])
    signal_mv = signal / gains
    # Create a time array based on the number of samples and the sampling frequency.
    time = np.arange(header["n_samples"]) / header["fs"]
    return header, time, signal, signal_mv


def parse_header_ephonogram(record_path: Path):
    """Parses the header file of an ePhonogram record."""
    lines = record_path.read_text(encoding="utf-8").strip().splitlines()
    record_name, n_sig, fs, n_samples = lines[0].split()[:4]

    channels = []
    for line in lines[1 : 1 + int(n_sig)]:
        parts = line.split()
        gain_text = parts[2]
        gain_value, _, unit_text = gain_text.partition("/")
        baseline_text = parts[2].partition("(")[2].partition(")")[0]
        gain_value = gain_value.partition("(")[0]
        channels.append(
            {
                "file_name": parts[0],
                "fmt": parts[1],
                "gain": float(gain_value),
                "baseline": float(baseline_text) if baseline_text else 0.0,
                "units": unit_text or "adu",
                "adc_zero": int(parts[4]),
                "init_value": int(parts[5]),
                "checksum": int(parts[6]),
                "block_size": int(parts[7]),
                "name": parts[-1],
            }
        )

    return {
        "record_name": record_name,
        "n_sig": int(n_sig),
        "fs": float(fs),
        "n_samples": int(n_samples),
        "channels": channels,
    }


def load_record_ephonogram(
    record_name: str,
    data_dir: Path,
    start_sample: int = 0,
    n_samples: Optional[int] = None,
):
    """Loads an ePhonogram record and converts the multiplexed signals to physical units."""
    header = parse_header_ephonogram(data_dir / f"{record_name}.hea")
    dat_path = data_dir / header["channels"][0]["file_name"]

    total_samples = header["n_samples"]
    n_sig = header["n_sig"]
    start_sample = max(0, int(start_sample))
    if start_sample >= total_samples:
        raise ValueError("start_sample must be smaller than the record length.")

    if n_samples is None:
        n_samples = total_samples - start_sample
    n_samples = min(int(n_samples), total_samples - start_sample)
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")

    offset = start_sample * n_sig * np.dtype("<i2").itemsize
    raw = np.fromfile(dat_path, dtype="<i2", count=n_samples * n_sig, offset=offset)
    signal = raw.reshape(-1, n_sig)

    gains = np.array([channel["gain"] for channel in header["channels"]], dtype=float)
    baselines = np.array(
        [channel["baseline"] for channel in header["channels"]],
        dtype=float,
    )
    signal_physical = (signal - baselines) / gains
    time = (start_sample + np.arange(n_samples)) / header["fs"]

    return header, time, signal, signal_physical


def get_signal_channel(signal: np.ndarray, header: dict, channel_name: str):
    """Returns a single signal channel by its name."""
    channel_names = [channel["name"] for channel in header["channels"]]
    if channel_name not in channel_names:
        raise ValueError(
            f"Unknown channel {channel_name!r}. Available: {channel_names}"
        )

    channel_index = channel_names.index(channel_name)
    return signal[:, channel_index]


def storage_url_from_db_path(db_path: Path):
    return f"sqlite:///{db_path.resolve().as_posix()}"


def db_path_from_storage(storage: str):
    parsed = urlparse(storage)
    if parsed.scheme != "sqlite":
        raise ValueError(
            f"Only sqlite storage URLs are supported by this script, got: {storage}"
        )

    db_path_str = parsed.path
    if db_path_str.startswith("//"):
        db_path_str = db_path_str[1:]

    return Path(db_path_str)


def build_default_db_path(
    study_dir: Path,
    study_name: str,
    readout_name: str,
    reservoir: str,
    nodes: int = None,
):
    if reservoir == "quantum":
        return study_dir / f"{study_name}_{readout_name}.sqlite3"
    return study_dir / f"{study_name}_{readout_name}_nodes_{nodes}.sqlite3"


def write_base_config(study_dir: Path, base_config: dict):
    base_config_path = study_dir / "base_config.json"
    base_config_path.write_text(json.dumps(base_config, indent=4))
    return base_config_path


def remove_existing_sqlite_files(db_path: Path):
    for candidate in (
        db_path,
        Path(f"{db_path}-shm"),
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-journal"),
    ):
        if candidate.exists():
            candidate.unlink()


def prepare_storage(args, base_config: dict, reservoir: str):
    study_dir = args.output_root.resolve() / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    base_config_path = write_base_config(study_dir, base_config)

    storage = args.storage
    if storage is None:
        if reservoir == "classical":
            db_path = build_default_db_path(
                study_dir=study_dir,
                study_name=args.study_name,
                readout_name=args.readout,
                reservoir=reservoir,
                nodes=args.nodes,
            )
        else:
            db_path = build_default_db_path(
                study_dir=study_dir,
                study_name=args.study_name,
                readout_name=args.readout,
                reservoir=reservoir,
            )
        storage = storage_url_from_db_path(db_path)
    else:
        db_path = db_path_from_storage(storage)

    if db_path.exists():
        if args.overwrite_existing_db:
            remove_existing_sqlite_files(db_path)
        elif not args.resume_existing_db:
            raise FileExistsError(
                "Database already exists. Use --resume-existing-db to append to it "
                "or --overwrite-existing-db to delete it and start fresh: "
                f"{db_path}"
            )

    return study_dir, base_config_path, storage, db_path
