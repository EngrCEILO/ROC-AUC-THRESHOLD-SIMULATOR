
# ============================================================
# ROC-AUC & THRESHOLD OPTIMIZATION SIMULATOR V4
# Same V3 Layout - Updated Histogram Y-Axis Ticks
# ============================================================

# STEP 1 - Import Libraries
# Purpose: Prepare machine learning and visualization tools.

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button
from matplotlib.gridspec import GridSpec

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_curve,
    roc_auc_score
)


# STEP 2 - Generate Synthetic Customer Data
# Purpose: Simulate 2,000 customers for churn prediction.

X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.75, 0.25],
    flip_y=0.04,
    random_state=42
)


# STEP 3 - Split Training and Testing Data
# Purpose: Evaluate the model on unseen customers.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# STEP 4 - Train Logistic Regression Model
# Purpose: Generate predicted churn probabilities.

model = LogisticRegression(max_iter=2000)

model.fit(X_train, y_train)

y_probability = model.predict_proba(X_test)[:, 1]


# STEP 5 - Calculate ROC Curve and AUC
# Purpose: Evaluate model ranking performance.

fpr_curve, tpr_curve, roc_thresholds = roc_curve(
    y_test,
    y_probability
)

auc_score = roc_auc_score(
    y_test,
    y_probability
)


# STEP 6 - Create Dashboard Layout
# Purpose: Separate header, graphs, and controls.

plt.style.use("dark_background")

fig = plt.figure(figsize=(16, 10))

fig.canvas.manager.set_window_title(
    "ROC-AUC Threshold Simulator V4"
)

gs = GridSpec(
    2,
    2,
    figure=fig,
    left=0.09,
    right=0.95,
    bottom=0.23,
    top=0.80,
    hspace=0.58,
    wspace=0.32
)

ax_roc = fig.add_subplot(gs[0, 0])
ax_metrics = fig.add_subplot(gs[0, 1])
ax_cm = fig.add_subplot(gs[1, 0])
ax_distribution = fig.add_subplot(gs[1, 1])


# STEP 6.1 - Create Fixed Main Title
# Purpose: Prevent title overlapping graphs.

fig.text(
    0.50,
    0.965,
    "INTERACTIVE ROC-AUC & THRESHOLD SIMULATOR",
    ha="center",
    va="center",
    fontsize=18,
    fontweight="bold",
    color="white"
)


# STEP 6.2 - Create Dynamic Information Header
# Purpose: Update threshold without moving title.

header_info = fig.text(
    0.50,
    0.920,
    "",
    ha="center",
    va="center",
    fontsize=12,
    color="cyan"
)


# STEP 7 - Define Live Dashboard Function
# Purpose: Recalculate metrics when threshold changes.

def update_dashboard(threshold):

    threshold = float(threshold)

    # STEP 7.1 - Generate Threshold-Based Predictions
    # Purpose: Classify customers as churn or no churn.

    y_pred = (
        y_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # STEP 7.2 - Calculate Classification Metrics
    # Purpose: Evaluate predictions at selected threshold.

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    tpr = recall

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    # STEP 7.3 - Update ROC Curve
    # Purpose: Show operating point for threshold.

    ax_roc.clear()

    ax_roc.plot(
        fpr_curve,
        tpr_curve,
        color="cyan",
        linewidth=2.5,
        label=f"ROC-AUC = {auc_score:.3f}"
    )

    ax_roc.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random Classifier"
    )

    ax_roc.scatter(
        fpr,
        tpr,
        color="orange",
        s=160,
        edgecolors="white",
        linewidths=1.5,
        zorder=5,
        label=f"Threshold = {threshold:.2f}"
    )

    ax_roc.set_title(
        "ROC Curve - Live Operating Point",
        fontsize=12,
        pad=12
    )

    ax_roc.set_xlabel(
        "False Positive Rate (FPR)",
        labelpad=8
    )

    ax_roc.set_ylabel(
        "True Positive Rate (TPR)",
        labelpad=8
    )

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)

    ax_roc.grid(alpha=0.20)

    ax_roc.legend(
        loc="lower right",
        fontsize=8
    )

    # STEP 7.4 - Update Classification Metrics
    # Purpose: Compare Accuracy, Precision, TPR, F1, FPR.

    ax_metrics.clear()

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall / TPR",
        "F1-Score",
        "FPR"
    ]

    metric_values = [
        accuracy,
        precision,
        tpr,
        f1,
        fpr
    ]

    metric_colors = [
        "steelblue",
        "mediumseagreen",
        "orange",
        "violet",
        "tomato"
    ]

    bars = ax_metrics.bar(
        metric_names,
        metric_values,
        color=metric_colors,
        width=0.65
    )

    ax_metrics.set_title(
        "Live Classification Metrics",
        fontsize=12,
        pad=12
    )

    ax_metrics.set_ylabel("Metric Score")
    ax_metrics.set_ylim(0, 1.15)

    ax_metrics.tick_params(
        axis="x",
        labelsize=9
    )

    for bar, value in zip(bars, metric_values):

        ax_metrics.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            fontsize=9,
            fontweight="bold"
        )

    ax_metrics.grid(
        axis="y",
        alpha=0.20
    )

    # STEP 7.5 - Update Confusion Matrix
    # Purpose: Display TP, TN, FP, FN for 600 customers.

    ax_cm.clear()

    cm = np.array([
        [tn, fp],
        [fn, tp]
    ])

    ax_cm.imshow(
        cm,
        cmap="Blues",
        vmin=0,
        vmax=max(1, cm.max())
    )

    ax_cm.set_title(
        f"Live Confusion Matrix (N={len(y_test)})",
        fontsize=12,
        pad=12
    )

    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])

    ax_cm.set_xticklabels([
        "No Churn",
        "Churn"
    ])

    ax_cm.set_yticklabels([
        "No Churn",
        "Churn"
    ])

    ax_cm.set_xlabel(
        "Predicted Class",
        labelpad=8
    )

    ax_cm.set_ylabel(
        "Actual Class",
        labelpad=8
    )

    cm_labels = [
        [f"TN\n{tn}", f"FP\n{fp}"],
        [f"FN\n{fn}", f"TP\n{tp}"]
    ]

    for i in range(2):
        for j in range(2):

            ax_cm.text(
                j,
                i,
                cm_labels[i][j],
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    # STEP 7.6 - Update Probability Distribution
    # Purpose: Display customer probability intervals.

    ax_distribution.clear()

    ax_distribution.hist(
        y_probability[y_test == 0],
        bins=25,
        range=(0, 1),
        alpha=0.65,
        color="skyblue",
        label="Actual No Churn"
    )

    ax_distribution.hist(
        y_probability[y_test == 1],
        bins=25,
        range=(0, 1),
        alpha=0.65,
        color="salmon",
        label="Actual Churn"
    )

    ax_distribution.axvline(
        threshold,
        color="yellow",
        linestyle="--",
        linewidth=2.5,
        label=f"Threshold = {threshold:.2f}"
    )

    ax_distribution.set_title(
        f"Predicted Probability Distribution (N={len(y_test)})",
        fontsize=12,
        pad=12
    )

    ax_distribution.set_xlabel(
        "Predicted Churn Probability",
        labelpad=8
    )

    ax_distribution.set_ylabel(
        "Customers per Probability Bin",
        labelpad=8
    )

    ax_distribution.set_xlim(0, 1)

    # STEP 7.6.1 - Restore Original Y-Axis Labels
    # Purpose: Show 0, 20, 40, 60, 80, 100, 120.
    # Keep extra space above 120 so bars are not clipped.

    ax_distribution.set_ylim(0, 140)

    ax_distribution.set_yticks(
        [0, 20, 40, 60, 80, 100, 120]
    )

    ax_distribution.grid(
        axis="y",
        alpha=0.15
    )

    ax_distribution.legend(
        loc="upper right",
        fontsize=8
    )

    # STEP 7.7 - Update Header Information
    # Purpose: Keep title and metric summary separate.

    header_info.set_text(
        f"ROC-AUC: {auc_score:.3f}     |     "
        f"Threshold: {threshold:.2f}     |     "
        f"Testing Customers: {len(y_test)}"
    )

    fig.canvas.draw_idle()


# STEP 8 - Create Threshold Slider
# Purpose: Adjust classification threshold interactively.

slider_axis = fig.add_axes([
    0.21,
    0.115,
    0.54,
    0.035
])

threshold_slider = Slider(
    ax=slider_axis,
    label="Threshold",
    valmin=0.0,
    valmax=1.0,
    valinit=0.50,
    valstep=0.01,
    color="deepskyblue"
)

threshold_slider.on_changed(
    update_dashboard
)


# STEP 9 - Create Reset Button
# Purpose: Reset threshold to 0.50.

reset_axis = fig.add_axes([
    0.83,
    0.10,
    0.10,
    0.065
])

reset_button = Button(
    ax=reset_axis,
    label="RESET",
    color="dimgray",
    hovercolor="gray"
)

reset_button.on_clicked(
    lambda event: threshold_slider.reset()
)


# STEP 10 - Add Instructions
# Purpose: Explain how to use the simulator.

fig.text(
    0.50,
    0.055,
    "Adjust the threshold to compare TPR, FPR, "
    "Precision, F1-Score and Confusion Matrix.",
    ha="center",
    fontsize=10,
    color="lightgray"
)


# STEP 11 - Launch Interactive Dashboard
# Purpose: Open the simulator window.

update_dashboard(0.50)

print("=" * 60)
print("ROC-AUC THRESHOLD SIMULATOR V4")
print("=" * 60)
print(f"Training Customers: {len(y_train)}")
print(f"Testing Customers: {len(y_test)}")
print(f"ROC-AUC Score: {auc_score:.4f}")
print("=" * 60)

plt.show()
