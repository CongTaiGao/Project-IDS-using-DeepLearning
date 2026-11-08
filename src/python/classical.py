import numpy as np
import torch
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader


def extract_features(loader, vocabulary):
    batches = DataLoader(
        loader.dataset, batch_size=loader.batch_size, shuffle=False
    )
    patterns = ("--", "../", "%2", "or", "union", "drop", "select", "script")
    p_ids = [
        torch.tensor([vocabulary.get(char, 1) for char in pattern])
        for pattern in patterns
    ]
    features, p_features, labels = [], [], []

    for ids, batch_y in batches:
        lengths = ids.ne(0).sum(1).clamp_min(1)
        counts = torch.zeros((len(ids), len(vocabulary)))
        counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float32))
        frequencies = counts[:, 1:] / lengths[:, None]
        length_ratio = lengths.float()[:, None] / ids.shape[1]
        features.append(torch.cat((frequencies, length_ratio), 1).numpy())

        matches = [
            (ids.unfold(1, len(code), 1) == code).all(2).any(1)
            for code in p_ids
        ]
        p_features.append(torch.stack(matches, 1).numpy())
        labels.append(batch_y.numpy())

    return (
        np.concatenate(features),
        np.concatenate(p_features),
        np.concatenate(labels),
    )


def make_features(loaders, split_id, vocabulary):
    raw = [extract_features(loader, vocabulary) for loader in loaders]
    base, patterns, labels = zip(*raw)
    x_if = [np.column_stack(pair) for pair in zip(base, patterns)]
    active = x_if[0].std(0) > 0
    x_if = [x[:, active] for x in x_if]
    keep = np.array(
        [
            np.unique(x_if[0][:, i], return_counts=True)[1].max()
            / len(x_if[0])
            < 0.9999
            for i in range(x_if[0].shape[1])
        ]
    )
    x_if = [x[:, keep] for x in x_if]

    chars = np.asarray([chr(256 + i) for i in range(len(vocabulary))])
    texts = []
    for loader in loaders:
        rows = (loader.dataset.X[i] for i in loader.dataset.indices)
        texts.append(["".join(chars[row[row != 0]]) for row in rows])
    vectorizer = CountVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        max_features=1024,
        lowercase=False,
        dtype=np.float32,
    ).fit(texts[0])
    counts = [vectorizer.transform(items) for items in texts]
    ngrams = [
        matrix.toarray()
        / np.maximum(
            np.array([len(text) - 1 for text in items], dtype=np.float32), 1
        )[:, None]
        for matrix, items in zip(counts, texts)
    ]
    x_if = [
        np.column_stack((x, ng)).astype(np.float64)
        for x, ng in zip(x_if, ngrams)
    ]
    del ngrams, texts, vectorizer
    pca = PCA(svd_solver="full").fit(x_if[0])
    keep = pca.explained_variance_ > 1e-12
    x_if = [pca.transform(x)[:, keep] for x in x_if]
    x_svm = [np.column_stack(pair) for pair in zip(base, patterns)]
    scaler = QuantileTransformer(
        n_quantiles=1000,
        output_distribution="uniform",
        subsample=None,
        random_state=split_id,
    )
    x_svm = [
        scaler.fit_transform(x_svm[0]),
        *(scaler.transform(x) for x in x_svm[1:]),
    ]
    svd = TruncatedSVD(n_components=16, random_state=split_id)
    reduced = [
        svd.fit_transform(counts[0]),
        *(svd.transform(x) for x in counts[1:]),
    ]
    scaler = QuantileTransformer(
        n_quantiles=1000,
        output_distribution="uniform",
        subsample=None,
        random_state=split_id,
    )
    reduced = [
        scaler.fit_transform(reduced[0]),
        *(scaler.transform(x) for x in reduced[1:]),
    ]
    x_svm = [np.column_stack((x, z)) for x, z in zip(x_svm, reduced)]
    return {"if": x_if, "svm": x_svm, "lof": base, "y": labels}


def make_ml(seed_id, features):
    return {
        "Isolation Forest": (
            IsolationForest(
                n_estimators=800,
                max_samples=1.0,
                max_features=0.5,
                contamination="auto",
                random_state=seed_id,
                n_jobs=2,
            ),
            *features["if"],
        ),
        "One-Class SVM": (
            OneClassSVM(kernel="rbf", gamma=1.5, nu=0.005, cache_size=2048),
            *features["svm"],
        ),
        "LOF": (
            # k=2–35 giảm Precision/F1 trên Validation split 986923.
            LocalOutlierFactor(
                n_neighbors=1, metric="euclidean", novelty=True, n_jobs=2
            ),
            *features["lof"],
        ),
    }
