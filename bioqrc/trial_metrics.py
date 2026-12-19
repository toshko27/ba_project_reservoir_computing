"""Trial metadata shared by the Bonn and MIT cross-validation studies."""

import numpy as np


def record_trial_metrics(
    trial,
    readout_name,
    val_acc,
    train_acc,
    val_f1,
    train_f1,
    val_recall,
    train_recall,
    val_precision,
    train_precision,
):
    """Store fold metrics and return mean validation accuracy, recall and F1."""
    mean_val_acc = float(np.mean(val_acc))
    mean_val_recall = float(np.mean(val_recall))
    mean_val_f1 = float(np.mean(val_f1))

    trial.set_user_attr("mean_train_accuracy", float(np.mean(train_acc)))
    trial.set_user_attr("mean_train_recall", float(np.mean(train_recall)))
    trial.set_user_attr("mean_val_f1", mean_val_f1)
    trial.set_user_attr("mean_val_precision", float(np.mean(val_precision)))
    trial.set_user_attr("mean_train_f1", float(np.mean(train_f1)))
    trial.set_user_attr("mean_train_precision", float(np.mean(train_precision)))
    trial.set_user_attr("readout", readout_name)
    trial.set_user_attr("val_accuracy_folds", val_acc.tolist())
    trial.set_user_attr("val_recall_folds", val_recall.tolist())
    trial.set_user_attr("val_f1_folds", val_f1.tolist())
    trial.set_user_attr("val_precision_folds", val_precision.tolist())
    trial.set_user_attr("train_accuracy_folds", train_acc.tolist())
    trial.set_user_attr("train_recall_folds", train_recall.tolist())

    return mean_val_acc, mean_val_recall, mean_val_f1
