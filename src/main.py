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


def parse_args():
    parser = argparse.ArgumentParser(description="Run the official iGRLDTI protocol.")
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
        default=ROOT_DIR / "results",
        help="Directory for reproduction metric CSV files.",
    )
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    return args


cli_args = parse_args()
np.random.seed(cli_args.seed)
torch.manual_seed(cli_args.seed)
print("Project path:", ROOT_DIR)

all_node_path = DATA_DIR / "Allnode_DrPr.csv"
alledge_path = DATA_DIR / "DrPrNum_DrPr.csv"
attr_path = DATA_DIR / "AllNodeAttribute_DrPr.csv"

# 读取文件
AllNode = pd.read_csv(all_node_path, names=[0, 1], skiprows=1)
Alledge = pd.read_csv(alledge_path, header=None)
features = pd.read_csv(attr_path, header=None)
features = features.iloc[:, 1:]

labels = pd.DataFrame(np.random.rand(len(AllNode), 1))
labels[0:549] = 0
labels[549:] = 1
labels = labels[0]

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

Positive = Alledge.copy()  # pd.read_csv('../data/DrPrNum_DrPr.csv',header=None)
AllNegative = pd.read_csv(DATA_DIR / "AllNegative_DrPr.csv", header=None)
Negative = AllNegative.sample(n=len(Positive), random_state=cli_args.negative_seed)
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
