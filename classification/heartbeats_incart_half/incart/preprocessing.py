import pickle

import numpy as np
import scipy.signal as sg
import wfdb

from .paths import RAW_DIR, SOURCE_SPLIT

sampling_rate = 257

# non-beat labels
invalid_labels = ["|", "~", "!", "+", "[", "]", '"', "x"]


def odd_kernel(size):
    size = int(size)
    if size % 2 == 0:
        size += 1
    return max(size, 3)


def worker(record):
    header = wfdb.rdheader((RAW_DIR / record).as_posix())

    print(f"\nRecord: {record}")
    for comment in header.comments:
        print(comment)
    # read Lead II signal & r-peaks position and labels
    signal = wfdb.rdrecord((RAW_DIR / record).as_posix(), channels=[1]).p_signal[:, 0]

    annotation = wfdb.rdann((RAW_DIR / record).as_posix(), extension="atr")
    r_peaks, labels = annotation.sample, np.array(annotation.symbol)

    # filtering uses a 200-ms width median filter and 600-ms width median filter
    baseline = sg.medfilt(
        sg.medfilt(signal, odd_kernel(0.2 * sampling_rate)),
        int(0.6 * sampling_rate) - 1,
    )
    filtered_signal = signal - baseline

    # remove non-beat labels
    indices = [i for i, label in enumerate(labels) if label not in invalid_labels]
    r_peaks, labels = r_peaks[indices], labels[indices]

    # align r-peaks
    newR = []
    for r_peak in r_peaks:
        # r_left = np.maximum(r_peak - int(tol * sampling_rate), 0)
        # r_right = np.minimum(r_peak + int(tol * sampling_rate), len(filtered_signal))
        # if r_left < r_right:
        #     newR.append(r_left + int(np.argmax(filtered_signal[r_left:r_right])))
        # newR.append(r_left + np.argmax(filtered_signal[r_left:r_right]))
        raw_left = int(r_peak - 0.05 * sampling_rate)
        raw_right = int(r_peak + 0.05 * sampling_rate)

        r_left = max(0, raw_left)
        r_right = min(len(filtered_signal), raw_right)
        if r_left >= r_right:
            print(
                f"Invalid interval in record {record}: "
                f"R={r_peak}, raw=({raw_left}, {raw_right}), "
                f"clipped=({r_left}, {r_right}), "
                f"signal length={len(filtered_signal)}"
            )
            continue

        segment = filtered_signal[r_left:r_right]
        newR.append(r_left + np.argmax(segment))
    r_peaks = np.array(newR, dtype="int")

    # remove inter-patient variation
    normalized_signal = filtered_signal / np.mean(filtered_signal[r_peaks])

    # AAMI categories
    AAMI = {
        "N": 0,
        "L": 0,
        "R": 0,
        "e": 0,
        "j": 0,
        "B": 0,
        "A": 1,
        "a": 1,
        "S": 1,
        "J": 1,
        "V": 2,
        "E": 2,
        "F": 3,
        "/": 4,
        "f": 4,
        "Q": 4,
    }
    categories = [AAMI.get(label, -1) for label in labels]
    unknown_count = categories.count(-1)
    print(f"Number of unknown labels: {unknown_count}")

    return {
        "record": record,
        "signal": normalized_signal,
        "r_peaks": r_peaks,
        "categories": categories,
    }


# Preserve the order of the saved 257 Hz split. The original set iteration
# order depended on the Python process even with the NumPy seed fixed.
TRAIN_RECORDS = (
    "I65",
    "I43",
    "I71",
    "I24",
    "I41",
    "I36",
    "I17",
    "I49",
    "I56",
    "I21",
    "I31",
    "I47",
    "I01",
    "I70",
    "I33",
    "I29",
    "I74",
    "I66",
    "I08",
    "I09",
    "I18",
    "I64",
    "I28",
    "I44",
    "I55",
    "I30",
    "I75",
    "I34",
    "I68",
    "I22",
    "I13",
    "I52",
    "I19",
    "I39",
    "I62",
    "I46",
    "I32",
)
TEST_RECORDS = (
    "I40",
    "I50",
    "I51",
    "I69",
    "I57",
    "I04",
    "I15",
    "I38",
    "I60",
    "I06",
    "I48",
    "I05",
    "I27",
    "I12",
    "I45",
    "I23",
    "I03",
    "I53",
    "I10",
    "I02",
    "I67",
    "I37",
    "I54",
    "I72",
    "I73",
    "I35",
    "I07",
    "I58",
    "I42",
    "I20",
    "I16",
    "I59",
    "I26",
    "I14",
    "I61",
    "I63",
    "I25",
    "I11",
)


def main():
    train_data = [worker(record) for record in TRAIN_RECORDS]
    test_data = [worker(record) for record in TEST_RECORDS]
    with SOURCE_SPLIT.open("wb") as handle:
        pickle.dump((train_data, test_data), handle, protocol=4)


if __name__ == "__main__":
    main()
