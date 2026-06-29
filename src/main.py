import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

pd.set_option("display.max_rows", 10)  # 调整pandas行的显示限制

from model import DNN
from train import *
from utils import *

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


@contextmanager
def timed_step(label, timings):
    start = perf_counter()
    print("[timer] START %s" % label, flush=True)
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        timings.append({"step": label, "seconds": elapsed})
        print("[timer] END %s: %.2fs" % (label, elapsed), flush=True)


def progress_range(start, stop, desc):
    values = range(start, stop)
    if tqdm is None:
        return values
    return tqdm(values, desc=desc, leave=False)


class ModelArgs:
    def __init__(self, k1=200):
        self.epochs = 200
        self.lr = 1e-1
        self.k1 = k1
        self.k2 = 10
        self.epsilon1 = 0.03
        self.epsilon2 = 0.05
        self.hidden = 64
        self.dropout = 0.5
        self.runs = 1


def find_positive_edge_file(dataset_dir):
    candidates = [
        dataset_dir / "DrPrNum_DrPr.csv",
        dataset_dir / "DrPrNum_Drpr.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    expected = ", ".join(str(path.name) for path in candidates)
    raise FileNotFoundError(f"Missing positive edge file in {dataset_dir}: {expected}")


def read_node_features(path, node_count):
    features = pd.read_csv(path, header=None)
    has_node_id = (
        features.shape[1] > 1
        and len(features) == node_count
        and features.iloc[:, 0].astype(int).tolist() == list(range(node_count))
    )
    if has_node_id:
        features = features.iloc[:, 1:]
    return features


def infer_drug_count(edges):
    if edges.empty:
        raise ValueError("Positive edge file is empty; cannot infer drug/target split.")
    return int(edges.iloc[:, 1].min())


def make_node_labels(node_count, drug_count):
    labels = pd.Series(np.zeros(node_count, dtype=np.int64))
    labels.iloc[drug_count:] = 1
    return labels


def validate_dataset(dataset_dir, all_node, features, positives, negatives):
    node_count = len(all_node)
    if len(features) != node_count:
        raise ValueError(
            f"Feature row count ({len(features)}) does not match node count ({node_count})."
        )
    for name, pairs in [("positive", positives), ("negative", negatives)]:
        if pairs.shape[1] < 2:
            raise ValueError(f"{name} pair file must contain at least two columns.")
        max_node_id = int(pairs.iloc[:, :2].max().max())
        min_node_id = int(pairs.iloc[:, :2].min().min())
        if min_node_id < 0 or max_node_id >= node_count:
            raise ValueError(
                f"{name} pair node ids out of range: min={min_node_id}, "
                f"max={max_node_id}, node_count={node_count}."
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Run iGRLDTI on an exported dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing NASNet/iGRLDTI-style dataset CSV files.",
    )
    parser.add_argument(
        "--split",
        choices=["official", "cv1", "cv2", "cv3"],
        default="official",
        help=(
            "Evaluation split protocol. cv1 is random pair-level CV; "
            "cv2 is cold-drug CV; cv3 is cold-target CV."
        ),
    )
    parser.add_argument(
        "--graph-scope",
        choices=["full", "train"],
        default="full",
        help="Use all positive edges or train-fold positive edges for graph smoothing.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for CV and GBDT."
    )
    parser.add_argument(
        "--negative-seed",
        type=int,
        default=520,
        help="Random seed for sampling negative DTI pairs.",
    )
    parser.add_argument("--folds", type=int, default=10, help="Number of CV folds.")
    parser.add_argument(
        "--k1",
        type=int,
        default=200,
        help="Feature smoothing depth. Default keeps the iGRLDTI setting.",
    )
    parser.add_argument(
        "--classifier",
        choices=["gbdt", "hist-gbdt"],
        default="gbdt",
        help="Classifier backend. gbdt preserves the original sklearn GBDT; hist-gbdt is faster for large smoke/adapted runs.",
    )
    parser.add_argument(
        "--gbdt-preset",
        choices=["paper", "fast"],
        default="paper",
        help=(
            "GBDT parameter preset. paper uses the original iGRLDTI setting "
            "(estimators/max_iter=499, depth=7); fast uses 100 and depth 3."
        ),
    )
    parser.add_argument(
        "--gbdt-estimators",
        type=int,
        default=None,
        help=(
            "Override number of GBDT estimators, or max_iter for hist-gbdt. "
            "Defaults come from --gbdt-preset."
        ),
    )
    parser.add_argument(
        "--gbdt-depth",
        type=int,
        default=None,
        help="Override GBDT max depth. Defaults come from --gbdt-preset.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional balanced pair cap for smoke tests; not for final reporting.",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=None,
        help="CUDA device id for the torch DNN forward. Omit to use cuda:0 when available.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for reproduction metric CSV files.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate dataset files and exit before running iGRLDTI.",
    )
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    if args.k1 < 1:
        parser.error("--k1 must be at least 1.")
    if args.gbdt_preset == "paper":
        preset_estimators = 499
        preset_depth = 7
    else:
        preset_estimators = 100
        preset_depth = 3
    if args.gbdt_estimators is None:
        args.gbdt_estimators = preset_estimators
    if args.gbdt_depth is None:
        args.gbdt_depth = preset_depth
    if args.gbdt_estimators < 1:
        parser.error("--gbdt-estimators must be at least 1.")
    if args.gbdt_depth < 1:
        parser.error("--gbdt-depth must be at least 1.")
    if args.max_pairs is not None and args.max_pairs < 2:
        parser.error("--max-pairs must be at least 2 when provided.")
    if args.gpu_id is not None and args.gpu_id < 0:
        parser.error("--gpu-id must be non-negative when provided.")
    args.dataset_dir = args.dataset_dir.resolve()
    if args.output_dir is None:
        args.output_dir = (
            ROOT_DIR / "results" / args.dataset_dir.name / args.split / args.graph_scope
        )
    return args


def select_torch_device(gpu_id):
    if not torch.cuda.is_available():
        if gpu_id is not None:
            raise RuntimeError("--gpu-id was provided, but CUDA is not available.")
        return torch.device("cpu")
    device_count = torch.cuda.device_count()
    if gpu_id is None:
        gpu_id = 0
    if gpu_id >= device_count:
        raise ValueError(
            "--gpu-id %d is out of range; visible CUDA device count is %d."
            % (gpu_id, device_count)
        )
    torch.cuda.set_device(gpu_id)
    return torch.device("cuda:%d" % gpu_id)


def load_exported_dataset(dataset_dir, timings):
    all_node_path = dataset_dir / "Allnode_DrPr.csv"
    alledge_path = find_positive_edge_file(dataset_dir)
    attr_path = dataset_dir / "AllNodeAttribute_DrPr.csv"
    negative_path = dataset_dir / "AllNegative_DrPr.csv"

    with timed_step("load dataset csv files", timings):
        all_node = pd.read_csv(all_node_path, header=None)
        positives = pd.read_csv(alledge_path, header=None)
        features = read_node_features(attr_path, len(all_node))
        negatives = pd.read_csv(negative_path, header=None)

    with timed_step("validate dataset contract", timings):
        validate_dataset(dataset_dir, all_node, features, positives, negatives)
        drug_count = infer_drug_count(positives)
        labels = make_node_labels(len(all_node), drug_count)
    return all_node, features, labels, positives, negatives, drug_count


def build_balanced_pairs(positives, negatives, seed, negative_seed, max_pairs=None):
    sample_count = min(len(positives), len(negatives))
    if max_pairs is not None:
        sample_count = min(sample_count, max_pairs)
    positive_pairs = positives.sample(n=sample_count, random_state=seed).copy()
    negative_pairs = negatives.sample(n=sample_count, random_state=negative_seed).copy()
    if sample_count < len(positives) or sample_count < len(negatives):
        print(
            "Balanced pair set uses %d positives and %d negatives "
            "(available positives=%d, negatives=%d)."
            % (sample_count, sample_count, len(positives), len(negatives))
        )
    if max_pairs is not None:
        print(
            "Smoke pair cap is active: using at most %d positives and %d negatives."
            % (max_pairs, max_pairs),
            flush=True,
        )
    positive_pairs[2] = 1
    negative_pairs[2] = 0
    return pd.concat([positive_pairs, negative_pairs]).reset_index(drop=True)


def compute_embeddings(graph_edges, raw_features, labels, model_args, device, seed, timings):
    print(
        "Building graph embedding: edges=%d, nodes=%d, k1=%d"
        % (len(graph_edges), len(raw_features), model_args.k1),
        flush=True,
    )
    torch.manual_seed(seed)
    with timed_step("build adjacency and feature tensors", timings):
        adj, features, labels, idx_train, idx_val, idx_test = load_data(
            graph_edges.iloc[:, :2], raw_features, labels
        )
    print("Adjacency and feature tensors are ready.", flush=True)

    with timed_step("prepare smoothing matrices", timings):
        node_sum = adj.shape[0]
        edge_sum = adj.sum() / 2
        row_sum = adj.sum(1) + 1
        norm_a_inf = row_sum / (2 * edge_sum + node_sum)

        adj_norm = sparse_mx_to_torch_sparse_tensor(aug_random_walk(adj))

    with timed_step("smoothing propagation", timings):
        features = F.normalize(features, p=1)
        feature_list = [features]
        for i in progress_range(1, model_args.k1, "smoothing"):
            feature_list.append(torch.spmm(adj_norm, feature_list[-1]))
            if i % 20 == 0 or i == model_args.k1 - 1:
                print(
                    "Smoothing propagation step %d/%d"
                    % (i, model_args.k1 - 1),
                    flush=True,
                )

    with timed_step("compute convergence reference", timings):
        norm_a_inf = torch.Tensor(norm_a_inf).view(-1, node_sum)
        norm_fea_inf = torch.mm(norm_a_inf, features)

    with timed_step("hop selection", timings):
        hops = torch.Tensor([0] * (adj.shape[0]))
        mask_before = torch.Tensor([False] * (adj.shape[0])).bool()

        for i in progress_range(0, model_args.k1, "hop selection"):
            dist = (feature_list[i] - norm_fea_inf).norm(2, 1)
            mask = (dist < model_args.epsilon1).masked_fill_(mask_before, False)
            mask_before.masked_fill_(mask, True)
            hops.masked_fill_(mask, i)
            if i % 20 == 0 or i == model_args.k1 - 1:
                print("Hop selection step %d/%d" % (i + 1, model_args.k1), flush=True)
        mask_final = torch.Tensor([True] * (adj.shape[0])).bool()
        mask_final.masked_fill_(mask_before, False)
        hops.masked_fill_(mask_final, model_args.k1 - 1)

    with timed_step("average smoothed features and DNN forward", timings):
        input_feature = aver(hops, adj, feature_list).to(device)
        model = DNN(features.shape[1], model_args.hidden, 64, model_args.dropout).to(device)
        model.eval()
        output, embedding = model(input_feature)
    print("Embedding matrix is ready: shape=%s" % (tuple(embedding.shape),), flush=True)
    return pd.DataFrame(embedding.detach().cpu().numpy())


def build_pair_features(embedding, pairs):
    return pd.concat(
        [
            embedding.loc[pairs[0].values.tolist()].reset_index(drop=True),
            embedding.loc[pairs[1].values.tolist()].reset_index(drop=True),
        ],
        axis=1,
    )


def build_classifier(classifier, seed, gbdt_estimators, gbdt_depth):
    if classifier == "gbdt":
        return GradientBoostingClassifier(
            n_estimators=gbdt_estimators,
            max_depth=gbdt_depth,
            subsample=0.85,
            random_state=seed,
        )
    if classifier == "hist-gbdt":
        return HistGradientBoostingClassifier(
            max_iter=gbdt_estimators,
            max_depth=gbdt_depth,
            learning_rate=0.1,
            early_stopping=False,
            random_state=seed,
        )
    raise ValueError("Unsupported classifier: %s" % classifier)


def evaluate_fold(
    fold,
    x_train,
    y_train,
    x_test,
    y_test,
    seed,
    classifier,
    gbdt_estimators,
    gbdt_depth,
    timings,
):
    print(
        "Fold %d: fitting %s on train=%d, test=%d, estimators/max_iter=%d, depth=%d"
        % (fold, classifier, len(x_train), len(x_test), gbdt_estimators, gbdt_depth),
        flush=True,
    )
    model = build_classifier(classifier, seed, gbdt_estimators, gbdt_depth)
    with timed_step("fold %d %s fit" % (fold, classifier), timings):
        model.fit(np.array(x_train), np.array(y_train))
    print("Fold %d: %s fit complete." % (fold, classifier), flush=True)
    with timed_step("fold %d %s predict" % (fold, classifier), timings):
        y_pred = model.predict(np.array(x_test))
        y_score = model.predict_proba(np.array(x_test))[:, 1]

    with timed_step("fold %d metric calculation" % fold, timings):
        fpr, tpr, thresholds = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        aupr = average_precision_score(y_test, y_score)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(
        "Fold %d(AUC=%0.4f, AUPR=%0.4f, F1=%0.4f, Precision=%0.4f, "
        "Recall=%0.4f, Specificity=%0.4f, Accuracy=%0.4f)"
        % (fold, roc_auc, aupr, f1, precision, recall, specificity, accuracy),
        flush=True,
    )
    return {
        "fold": fold,
        "auc": roc_auc,
        "aupr": aupr,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": fpr,
        "tpr": tpr,
    }


def summarize_metrics(fold_results, mean_fpr):
    tprs = []
    for result in fold_results:
        tprs.append(np.interp(mean_fpr, result["fpr"], result["tpr"]))
        tprs[-1][0] = 0.0
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0

    metric_summary = pd.DataFrame(
        {
            "metric": [
                "AUC",
                "AUPR",
                "F1-score",
                "Precision",
                "Recall/Sensitivity",
                "Specificity",
                "Accuracy",
            ],
            "mean": [
                np.mean([r["auc"] for r in fold_results]),
                np.mean([r["aupr"] for r in fold_results]),
                np.mean([r["f1"] for r in fold_results]),
                np.mean([r["precision"] for r in fold_results]),
                np.mean([r["recall"] for r in fold_results]),
                np.mean([r["specificity"] for r in fold_results]),
                np.mean([r["accuracy"] for r in fold_results]),
            ],
            "std": [
                np.std([r["auc"] for r in fold_results]),
                np.std([r["aupr"] for r in fold_results]),
                np.std([r["f1"] for r in fold_results]),
                np.std([r["precision"] for r in fold_results]),
                np.std([r["recall"] for r in fold_results]),
                np.std([r["specificity"] for r in fold_results]),
                np.std([r["accuracy"] for r in fold_results]),
            ],
        }
    )
    return metric_summary, auc(mean_fpr, mean_tpr)


def serializable_fold_results(fold_results):
    rows = []
    for result in fold_results:
        rows.append({key: value for key, value in result.items() if key not in {"fpr", "tpr"}})
    return rows


def make_pair_level_folds(pair_table, labels, folds, seed):
    skf = StratifiedKFold(n_splits=folds, random_state=seed, shuffle=True)
    for fold, (train_index, test_index) in enumerate(skf.split(pair_table, labels)):
        yield fold, train_index, test_index


def make_cold_entity_folds(pair_table, entity_col, entity_name, folds, seed):
    entity_ids = np.array(sorted(pair_table[entity_col].unique()))
    if len(entity_ids) < folds:
        raise ValueError(
            "Cannot build %d cold-%s folds from only %d unique %ss."
            % (folds, entity_name, len(entity_ids), entity_name)
        )
    kf = KFold(n_splits=folds, random_state=seed, shuffle=True)
    all_index = np.arange(len(pair_table))
    for fold, (_, test_entity_index) in enumerate(kf.split(entity_ids)):
        test_entities = set(entity_ids[test_entity_index])
        test_mask = pair_table[entity_col].isin(test_entities).to_numpy()
        test_index = all_index[test_mask]
        train_index = all_index[~test_mask]
        train_labels = set(pair_table.iloc[train_index][2].unique())
        test_labels = set(pair_table.iloc[test_index][2].unique())
        if train_labels != {0, 1} or test_labels != {0, 1}:
            raise ValueError(
                "Cold-%s fold %d is not binary in train/test labels: train=%s, test=%s"
                % (entity_name, fold, sorted(train_labels), sorted(test_labels))
            )
        train_entities = set(pair_table.iloc[train_index][entity_col].unique())
        if train_entities.intersection(test_entities):
            raise AssertionError(
                "Cold-%s fold %d leaked test %ss into train."
                % (entity_name, fold, entity_name)
            )
        yield fold, train_index, test_index


def make_folds(pair_table, split, folds, seed):
    labels = pair_table[2]
    if split in {"official", "cv1"}:
        yield from make_pair_level_folds(pair_table, labels, folds, seed)
    elif split == "cv2":
        yield from make_cold_entity_folds(pair_table, 0, "drug", folds, seed)
    elif split == "cv3":
        yield from make_cold_entity_folds(pair_table, 1, "target", folds, seed)
    else:
        raise ValueError("Unsupported split protocol: %s" % split)


def main():
    timings = []
    cli_args = parse_args()
    np.random.seed(cli_args.seed)
    torch.manual_seed(cli_args.seed)

    print("Project path:", ROOT_DIR)
    print("Dataset path:", cli_args.dataset_dir)
    print("Split protocol:", cli_args.split)
    print("Graph scope:", cli_args.graph_scope)
    print("Classifier backend:", cli_args.classifier)
    print(
        "GBDT preset: %s (estimators/max_iter=%d, depth=%d)"
        % (cli_args.gbdt_preset, cli_args.gbdt_estimators, cli_args.gbdt_depth)
    )

    all_node, raw_features, labels, positives, negatives, drug_count = (
        load_exported_dataset(cli_args.dataset_dir, timings)
    )
    print(
        "Loaded dataset: nodes=%d, drugs=%d, targets=%d, features=%d, positives=%d, negatives=%d"
        % (
            len(all_node),
            drug_count,
            len(all_node) - drug_count,
            raw_features.shape[1],
            len(positives),
            len(negatives),
        )
    )

    if cli_args.validate_only:
        print("Dataset validation passed.")
        return

    with timed_step("build balanced pair table", timings):
        pair_table = build_balanced_pairs(
            positives,
            negatives,
            cli_args.seed,
            cli_args.negative_seed,
            max_pairs=cli_args.max_pairs,
        )
    model_args = ModelArgs(k1=cli_args.k1)
    device = select_torch_device(cli_args.gpu_id)
    print("Torch device for DNN forward: %s" % device, flush=True)
    mean_fpr = np.linspace(0, 1, 1000)
    fold_results = []

    full_embedding = None
    if cli_args.graph_scope == "full":
        print("Computing full-graph iGRLDTI embedding...")
        full_embedding = compute_embeddings(
            positives,
            raw_features,
            labels,
            model_args,
            device,
            cli_args.seed,
            timings,
        )

    print("%d fold CV" % cli_args.folds)
    for fold, train_index, test_index in make_folds(
        pair_table, cli_args.split, cli_args.folds, cli_args.seed
    ):
        train_pairs = pair_table.iloc[train_index].reset_index(drop=True)
        test_pairs = pair_table.iloc[test_index].reset_index(drop=True)

        if cli_args.graph_scope == "train":
            train_positive_edges = train_pairs[train_pairs[2] == 1].iloc[:, :2]
            print(
                "Fold %d: computing train-graph embedding with %d positive edges."
                % (fold, len(train_positive_edges))
            )
            embedding = compute_embeddings(
                train_positive_edges,
                raw_features,
                labels,
                model_args,
                device,
                cli_args.seed,
                timings,
            )
        else:
            embedding = full_embedding

        with timed_step("fold %d build pair features" % fold, timings):
            x_train = build_pair_features(embedding, train_pairs)
            x_test = build_pair_features(embedding, test_pairs)
        result = evaluate_fold(
            fold,
            x_train,
            train_pairs[2],
            x_test,
            test_pairs[2],
            cli_args.seed,
            cli_args.classifier,
            cli_args.gbdt_estimators,
            cli_args.gbdt_depth,
            timings,
        )
        fold_results.append(result)

    with timed_step("summarize cross-fold metrics", timings):
        metric_summary, mean_curve_auc = summarize_metrics(fold_results, mean_fpr)

    print("\n%d-fold metric summary:" % cli_args.folds)
    for _, row in metric_summary.iterrows():
        print("%s = %0.4f +/- %0.4f" % (row["metric"], row["mean"], row["std"]))
    print("Mean ROC curve AUC=%0.4f" % mean_curve_auc)

    results_dir = cli_args.output_dir
    os.makedirs(results_dir, exist_ok=True)
    result_prefix = "igrldti_%s_%s_%s_%dfold" % (
        cli_args.classifier,
        cli_args.split,
        cli_args.graph_scope,
        cli_args.folds,
    )
    pd.DataFrame(serializable_fold_results(fold_results)).to_csv(
        results_dir / ("%s_metrics.csv" % result_prefix), index=False
    )
    metric_summary.to_csv(
        results_dir / ("%s_metric_summary.csv" % result_prefix), index=False
    )
    pd.DataFrame(timings).to_csv(
        results_dir / ("%s_timings.csv" % result_prefix), index=False
    )
    print("Saved fold metrics to %s" % results_dir)


if __name__ == "__main__":
    main()
