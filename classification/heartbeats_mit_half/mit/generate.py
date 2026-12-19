import pickle

import numpy as np

from mit.paths import DATASET_PATH, SOURCE_DATASET

DROP_Q = True
BEFORE = 90
AFTER = 110


def process_record(record):
    labels = []
    cutted_beats = []
    record_numbers = []

    signal = np.asarray(record["signal"])
    r_peaks = np.asarray(record["r_peaks"])
    categories = np.asarray(record["categories"])
    record_number = record["record"]

    for idx in range(len(r_peaks)):
        if DROP_Q and categories[idx] == 4:
            continue

        start = int(r_peaks[idx] - BEFORE)
        end = int(r_peaks[idx] + AFTER)

        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        if len(beat) != BEFORE + AFTER:
            continue

        cutted_beats.append(beat)
        labels.append(int(categories[idx]))
        record_numbers.append(record_number)

    return {
        "record": record_number,
        "labels": labels,
        "record_numbers": record_numbers,
        "cutted_beats": cutted_beats,
    }


def process_split(split_data):
    labels = []
    cutted_beats = []
    record_numbers = []

    results = [process_record(record) for record in split_data]

    for i, result in enumerate(results, start=1):
        print(f"Finished record {result['record']} ({i}/{len(split_data)})")
        cutted_beats.extend(result["cutted_beats"])
        labels.extend(result["labels"])
        record_numbers.extend(result["record_numbers"])

    return {"beats": cutted_beats, "labels": labels, "record_numbers": record_numbers}


def generate_dataset(source, output):
    with source.open("rb") as handle:
        train_records, test_records = pickle.load(handle)

    train_data = process_split(train_records)
    test_data = process_split(test_records)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump((train_data, test_data), handle, protocol=4)
    print("Done!")


def main():
    generate_dataset(SOURCE_DATASET, DATASET_PATH)


if __name__ == "__main__":
    main()
