import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def eval_t(
    y_val,
    s_val,
    y_test=None,
    s_test=None,
    beta=1.0,
    min_p=None,
    min_r=None,
    max_fpr=0.10,
):
    precision, recall, thresholds = precision_recall_curve(y_val, s_val)
    neg = np.sort(np.asarray(s_val)[np.asarray(y_val) == 0])
    fpr = (len(neg) - np.searchsorted(neg, thresholds, side="left")) / max(
        len(neg), 1
    )
    thresholds = np.append(thresholds, np.nextafter(np.max(s_val), np.inf))
    precision = np.append(precision[:-1], 1.0)
    recall = np.append(recall[:-1], 0.0)
    fpr = np.append(fpr, 0.0)
    denominator = beta**2 * precision + recall
    f_beta = np.divide(
        (1 + beta**2) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    valid = fpr <= max_fpr
    if min_p is not None:
        valid &= precision > min_p
    if min_r is not None:
        valid &= recall > min_r
    threshold = float(thresholds[np.argmax(np.where(valid, f_beta, -np.inf))])

    splits = [("Validation", y_val, s_val)]
    if y_test is not None:
        splits.append(("Test", y_test, s_test))

    rows = []
    for split, labels, scores in splits:
        pred = (scores >= threshold).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "Tập": split,
                "T*": threshold,
                "Accuracy": accuracy_score(labels, pred),
                "Precision": precision_score(labels, pred, zero_division=0),
                "Recall": recall_score(labels, pred, zero_division=0),
                "F1": f1_score(labels, pred, zero_division=0),
                "F2": fbeta_score(labels, pred, beta=2, zero_division=0),
                "AUROC": roc_auc_score(labels, scores),
                "AUPRC": average_precision_score(labels, scores),
                "FPR": fp / (tn + fp),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )

    return threshold, rows


def make_stage_rows(
    rows,
    scope,
    stage,
    split_no,
    split,
    seed_id,
    epoch,
    max_epochs,
    fine_tune_epochs=None,
):
    records = [
        {
            **row,
            "Scope": scope,
            "Stage": stage,
            "Split": split_no,
            "Split Seed": split.seed,
            "Seed": int(seed_id),
            "Epoch chọn": epoch,
            "Max epochs": max_epochs,
        }
        for row in rows
    ]
    if fine_tune_epochs is not None:
        for record in records:
            record["Fine-tune epochs"] = fine_tune_epochs
    return records
