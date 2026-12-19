# MIT-BIH half split

The checkout omits the data pickles. Restore `processed/mitdb_beats.pkl`
here, preserving its modification time to resume a saved sweep. Alternatively,
place the original train/test split at `source/mitdb.pkl` here and run
`python generate_mitdb_heartbeats.py` from
[the MIT half experiment](../../../classification/heartbeats_mit_half/README.md).
This overwrites the processed split.

The generator expects a pickled pair of training and test record collections.
Each record supplies `record`, `signal`, `r_peaks` and `categories`. It extracts
200-sample beats and preserves the supplied split. Preparing the original
split from raw recordings requires a separate preprocessing step.

The processed pickle contains a pair of dictionaries in training, test order.
Each dictionary has aligned `beats`, `labels` and `record_numbers` lists.
The reference split has 51,001 training beats and 49,690 test beats before
the classification workers select labels 0, 1 and 2. Keep the record IDs
with the beats so that cross-validation can group them by record.
