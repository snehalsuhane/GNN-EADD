import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    roc_curve, 
    precision_recall_curve
)

# ---------------------------------------------------------
# 1. Configuration & Path Setup
# ---------------------------------------------------------
# We assume this script is run from within the "Evaluation_Metrics" folder
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(ROOT_DIR)

SCORES_PATH = os.path.join(PROJECT_DIR, 'anomaly_scores_stage2.npy')
LABELS_PATH = os.path.join(PROJECT_DIR, 'labels.npy')
OUTPUT_DIR = ROOT_DIR  # Save outputs in the current Evaluation_Metrics folder

def ensure_files_exist():
    if not os.path.exists(SCORES_PATH):
        raise FileNotFoundError(f"Missing scores file: {SCORES_PATH}. Ensure stage2.py has been executed.")
    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(f"Missing labels file: {LABELS_PATH}. Ensure generate_labels.py has been executed.")

# ---------------------------------------------------------
# 2. Replicate Train/Val/Test Split (From stage2.py)
# ---------------------------------------------------------
def get_test_set_indices(num_labels, train_ratio=0.6, val_ratio=0.2, seed=42):
    """Replicates the PyTorch random split to evaluate only on the test set."""
    torch.manual_seed(seed)
    perm = torch.randperm(num_labels)
    n_train = int(num_labels * train_ratio)
    n_val   = int(num_labels * val_ratio)
    
    # Return only the test permutation indices
    test_idx = perm[n_train + n_val:]
    return test_idx.numpy()

# ---------------------------------------------------------
# 3. Compute Metrics (From Paper Section V.A.3)
# ---------------------------------------------------------
def compute_metrics(y_true, y_scores, k=100):
    # 1. AUC-ROC & AUC-PR
    auc_roc = roc_auc_score(y_true, y_scores)
    auc_pr = average_precision_score(y_true, y_scores)
    
    # Sort scores descending for Top-K metrics
    sorted_indices = np.argsort(y_scores)[::-1]
    sorted_true = y_true[sorted_indices]
    
    # 2. Precision@K and Recall@K
    top_k_true = sorted_true[:k]
    precision_at_k = np.sum(top_k_true) / k
    recall_at_k = np.sum(top_k_true) / np.sum(y_true)
    
    # 3. F1-Score (Optimal Threshold)
    # The paper calculates a single F1 score. We find the threshold that maximizes F1 on the PR-curve.
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    
    # Handle division by zero
    numerator = 2 * (precision * recall)
    denominator = (precision + recall)
    f1_scores = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)
    
    best_f1 = np.max(f1_scores)
    best_thresh_idx = np.argmax(f1_scores)
    # thresholds array is len(precision)-1, so we handle the index carefully
    best_thresh = thresholds[best_thresh_idx] if best_thresh_idx < len(thresholds) else thresholds[-1]
    
    return {
        'AUC-ROC': auc_roc,
        'AUC-PR': auc_pr,
        f'Precision@{k}': precision_at_k,
        f'Recall@{k}': recall_at_k,
        'Best_F1-score': best_f1,
        'Best_F1_Threshold': best_thresh
    }

# ---------------------------------------------------------
# 4. Generate & Save Visualizations
# ---------------------------------------------------------
def plot_roc_curve(y_true, y_scores, auc_roc):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'GNN-EADD (AUC = {auc_roc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'ROC_Curve.png'), dpi=300)
    plt.close()

def plot_pr_curve(y_true, y_scores, auc_pr):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'GNN-EADD (AUC-PR = {auc_pr:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall (PR) Curve', fontsize=14)
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'PR_Curve.png'), dpi=300)
    plt.close()

# ---------------------------------------------------------
# 5. Main Execution
# ---------------------------------------------------------
def main():
    print("Initializing GNN-EADD Evaluation Module...")
    ensure_files_exist()
    
    # Load Data
    print("Loading scores and labels...")
    all_scores = np.load(SCORES_PATH)
    labels_data = np.load(LABELS_PATH)
    
    # Extract Graph IDs and Labels
    labeled_global_ids = labels_data[:, 0].astype(int)
    labeled_y = labels_data[:, 1].astype(int)
    
    # Isolate Test Set
    num_labels = len(labeled_global_ids)
    test_indices = get_test_set_indices(num_labels)
    
    test_global_ids = labeled_global_ids[test_indices]
    test_y_true = labeled_y[test_indices]
    test_y_scores = all_scores[test_global_ids]  # Retrieve score using the actual global node ID
    
    print(f"Evaluating on Test Split: {len(test_y_true)} nodes ({np.sum(test_y_true)} anomalies, {len(test_y_true)-np.sum(test_y_true)} normal)")
    
    # Calculate Metrics
    metrics = compute_metrics(test_y_true, test_y_scores, k=100)
    
    # Display and Save Report
    report_text = "="*50 + "\n"
    report_text += "      GNN-EADD STAGE 2 EVALUATION METRICS\n"
    report_text += "="*50 + "\n"
    for metric, value in metrics.items():
        report_text += f"{metric:<20}: {value:.4f}\n"
    report_text += "="*50 + "\n"
    
    print("\n" + report_text)
    
    with open(os.path.join(OUTPUT_DIR, 'Evaluation_Report.txt'), 'w') as f:
        f.write(report_text)
        
    # Generate Plots
    print("Generating ROC and PR Curves...")
    plot_roc_curve(test_y_true, test_y_scores, metrics['AUC-ROC'])
    plot_pr_curve(test_y_true, test_y_scores, metrics['AUC-PR'])
    
    print(f"Done! All reports and graphs saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()