import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_rows", 10)  # 调整pandas行的显示限制

from model import DNN
from train import *
from utils import *

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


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
    args.dataset_dir = args.dataset_dir.resolve()
    if args.output_dir is None:
        args.output_dir = ROOT_DIR / "results" / args.dataset_dir.name
    return args


cli_args = parse_args()
np.random.seed(cli_args.seed)
torch.manual_seed(cli_args.seed)
print("Project path:", ROOT_DIR)
print("Dataset path:", cli_args.dataset_dir)

all_node_path = cli_args.dataset_dir / "Allnode_DrPr.csv"
alledge_path = find_positive_edge_file(cli_args.dataset_dir)
attr_path = cli_args.dataset_dir / "AllNodeAttribute_DrPr.csv"
negative_path = cli_args.dataset_dir / "AllNegative_DrPr.csv"

# 读取文件
AllNode = pd.read_csv(all_node_path, header=None)
Alledge = pd.read_csv(alledge_path, header=None)
features = read_node_features(attr_path, len(AllNode))
AllNegative = pd.read_csv(negative_path, header=None)

validate_dataset(cli_args.dataset_dir, AllNode, features, Alledge, AllNegative)
drug_count = infer_drug_count(Alledge)
labels = make_node_labels(len(AllNode), drug_count)
print(
    "Loaded dataset: nodes=%d, drugs=%d, targets=%d, features=%d, positives=%d, negatives=%d"
    % (
        len(AllNode),
        drug_count,
        len(AllNode) - drug_count,
        features.shape[1],
        len(Alledge),
        len(AllNegative),
    )
)

if cli_args.validate_only:
    print("Dataset validation passed.")
    raise SystemExit(0)

adj, features, labels, idx_train, idx_val, idx_test = load_data(
    Alledge, features, labels
)


# set parameter
class item:
    def __init__(self):
        self.epochs = 200
        self.lr = 1e-1
        self.k1 = 200
        self.k2 = 10
        self.epsilon1 = 0.03
        self.epsilon2 = 0.05
        self.hidden = 64
        self.dropout = 0.5
        self.runs = 1


args = item()

node_sum = adj.shape[0]
edge_sum = adj.sum() / 2
row_sum = adj.sum(1) + 1
norm_a_inf = row_sum / (2 * edge_sum + node_sum)

adj_norm = sparse_mx_to_torch_sparse_tensor(aug_random_walk(adj))

features = F.normalize(features, p=1)
feature_list = []
feature_list.append(features)
for i in range(1, args.k1):
    feature_list.append(torch.spmm(adj_norm, feature_list[-1]))

norm_a_inf = torch.Tensor(norm_a_inf).view(-1, node_sum)
norm_fea_inf = torch.mm(norm_a_inf, features)

hops = torch.Tensor([0] * (adj.shape[0]))
mask_before = torch.Tensor([False] * (adj.shape[0])).bool()

for i in range(args.k1):
    dist = (feature_list[i] - norm_fea_inf).norm(2, 1)
    mask = (dist < args.epsilon1).masked_fill_(mask_before, False)
    mask_before.masked_fill_(mask, True)
    hops.masked_fill_(mask, i)
mask_final = torch.Tensor([True] * (adj.shape[0])).bool()
mask_final.masked_fill_(mask_before, False)
hops.masked_fill_(mask_final, args.k1 - 1)
print("Local Smoothing Iteration calculation is done.")

input_feature = aver(hops, adj, feature_list)
print("Local Smoothing is done.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

n_class = 64  # (labels.max()+1).item()

input_feature = input_feature.to(device)

print("Start training...")

model = DNN(features.shape[1], args.hidden, n_class, args.dropout).to(device)
model.eval()
output, Emdebding = model(input_feature)  # .cpu()
Emdebding_GCN = pd.DataFrame(Emdebding.detach().cpu().numpy())
# Emdebding_GCN.to_csv('../data/Emdebding_GCN2_DrPr.csv', header=None,index=False)

sample_count = min(len(Alledge), len(AllNegative))
Positive = Alledge.sample(n=sample_count, random_state=cli_args.seed).copy()
Negative = AllNegative.sample(n=sample_count, random_state=cli_args.negative_seed)
if sample_count < len(Alledge) or sample_count < len(AllNegative):
    print(
        "Balanced pair set uses %d positives and %d negatives "
        "(available positives=%d, negatives=%d)."
        % (sample_count, sample_count, len(Alledge), len(AllNegative))
    )
Positive[2] = Positive.apply(lambda x: 1 if x[0] < 0 else 1, axis=1)
Negative[2] = Negative.apply(lambda x: 0 if x[0] < 0 else 0, axis=1)
result = pd.concat([Positive, Negative]).reset_index(drop=True)
X = pd.concat(
    [
        Emdebding_GCN.loc[result[0].values.tolist()].reset_index(drop=True),
        Emdebding_GCN.loc[result[1].values.tolist()].reset_index(drop=True),
    ],
    axis=1,
)
Y = result[2]

from sklearn.ensemble import GradientBoostingClassifier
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
from sklearn.model_selection import StratifiedKFold

NmedEdge = 499
DmedEdge = 7
SmedEdge = 0.85
k_fold = cli_args.folds
print("%d fold CV" % k_fold)
i = 0
tprs = []
aucs = []
auprs = []
accuracies = []
precisions = []
recalls = []
specificities = []
f1s = []
mean_fpr = np.linspace(0, 1, 1000)
fold_results = []

skf = StratifiedKFold(n_splits=k_fold, random_state=cli_args.seed, shuffle=True)
for train_index, test_index in skf.split(X, Y):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    Y_train, Y_test = Y.iloc[train_index], Y.iloc[test_index]
    model = GradientBoostingClassifier(
        n_estimators=NmedEdge,
        max_depth=DmedEdge,
        subsample=SmedEdge,
        random_state=cli_args.seed,
    )
    model.fit(np.array(X_train), np.array(Y_train))
    y_pred = model.predict(np.array(X_test))
    y_score = model.predict_proba(np.array(X_test))[:, 1]

    fpr, tpr, thresholds = roc_curve(Y_test, y_score)
    tprs.append(np.interp(mean_fpr, fpr, tpr))
    tprs[-1][0] = 0.0

    roc_auc = auc(fpr, tpr)
    aupr = average_precision_score(Y_test, y_score)
    accuracy = accuracy_score(Y_test, y_pred)
    precision = precision_score(Y_test, y_pred, zero_division=0)
    recall = recall_score(Y_test, y_pred, zero_division=0)
    f1 = f1_score(Y_test, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(Y_test, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    aucs.append(roc_auc)
    auprs.append(aupr)
    accuracies.append(accuracy)
    precisions.append(precision)
    recalls.append(recall)
    specificities.append(specificity)
    f1s.append(f1)

    fold_results.append(
        {
            "fold": i,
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
        }
    )
    print(
        "Fold %d(AUC=%0.4f, AUPR=%0.4f, F1=%0.4f, Precision=%0.4f, "
        "Recall=%0.4f, Specificity=%0.4f, Accuracy=%0.4f)"
        % (i, roc_auc, aupr, f1, precision, recall, specificity, accuracy)
    )
    i += 1

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_curve_auc = auc(mean_fpr, mean_tpr)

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
            np.mean(aucs),
            np.mean(auprs),
            np.mean(f1s),
            np.mean(precisions),
            np.mean(recalls),
            np.mean(specificities),
            np.mean(accuracies),
        ],
        "std": [
            np.std(aucs),
            np.std(auprs),
            np.std(f1s),
            np.std(precisions),
            np.std(recalls),
            np.std(specificities),
            np.std(accuracies),
        ],
    }
)

print("\n%d-fold metric summary:" % k_fold)
for _, row in metric_summary.iterrows():
    print("%s = %0.4f ± %0.4f" % (row["metric"], row["mean"], row["std"]))
print("Mean ROC curve AUC=%0.4f" % mean_curve_auc)

results_dir = cli_args.output_dir
os.makedirs(results_dir, exist_ok=True)
result_prefix = "igrldti_%dfold" % k_fold
pd.DataFrame(fold_results).to_csv(
    results_dir / ("%s_metrics.csv" % result_prefix), index=False
)
metric_summary.to_csv(
    results_dir / ("%s_metric_summary.csv" % result_prefix), index=False
)
print("Saved fold metrics to %s" % results_dir)
