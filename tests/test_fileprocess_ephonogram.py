from pathlib import Path

import numpy as np
import pytest

from bioqrc.fileprocess import (
    get_signal_channel,
    load_record_ephonogram,
    parse_header_ephonogram,
)


def test_parse_header_ephonogram_reads_channel_metadata(tmp_path):
    header_path = tmp_path / "sample.hea"
    header_path.write_text(
        "\n".join(
            [
                "sample 2 1000 4",
                "sample.dat 16 200(-10)/mV 0 0 0 0 0 ECG",
                "sample.dat 16 400(-20)/mV 0 0 0 0 0 PCG",
            ]
        ),
        encoding="utf-8",
    )

    header = parse_header_ephonogram(header_path)

    assert header["record_name"] == "sample"
    assert header["n_sig"] == 2
    assert header["fs"] == 1000.0
    assert header["n_samples"] == 4
    assert header["channels"][0]["baseline"] == -10.0
    assert header["channels"][1]["name"] == "PCG"


def test_load_record_ephonogram_reads_window_and_scales_samples(tmp_path):
    data_dir = Path(tmp_path)
    (data_dir / "sample.hea").write_text(
        "\n".join(
            [
                "sample 2 1000 4",
                "sample.dat 16 200(-10)/mV 0 0 0 0 0 ECG",
                "sample.dat 16 400(-20)/mV 0 0 0 0 0 PCG",
            ]
        ),
        encoding="utf-8",
    )
    np.array(
        [
            110,
            220,
            210,
            420,
            310,
            620,
            410,
            820,
        ],
        dtype="<i2",
    ).tofile(data_dir / "sample.dat")

    header, time, signal_raw, signal_physical = load_record_ephonogram(
        record_name="sample",
        data_dir=data_dir,
        start_sample=1,
        n_samples=2,
    )

    np.testing.assert_array_equal(signal_raw, np.array([[210, 420], [310, 620]]))
    np.testing.assert_allclose(signal_physical, np.array([[1.1, 1.1], [1.6, 1.6]]))
    np.testing.assert_allclose(time, np.array([0.001, 0.002]))
    np.testing.assert_allclose(
        get_signal_channel(signal_physical, header, "ECG"),
        np.array([1.1, 1.6]),
    )


def test_get_signal_channel_rejects_unknown_name():
    header = {"channels": [{"name": "ECG"}, {"name": "PCG"}]}
    signal = np.zeros((3, 2))

    with pytest.raises(ValueError):
        get_signal_channel(signal, header, "EEG")
