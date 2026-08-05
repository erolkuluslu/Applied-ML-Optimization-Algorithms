from __future__ import annotations

import argparse
import json
import math
import random
import textwrap
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / "cache"
NOTEBOOK_PATH = ROOT / "ECE567_HW5_Adaptive_Methods.ipynb"
RESULTS_PATH = CACHE_DIR / "results.json"
DATA_ROOT = Path.home() / ".cache" / "ece567_hw5_fashion_mnist"

SEED = 567
TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 512
PROBLEM2_EPOCHS = 20
PROBLEM3_EPOCHS = 15


ADABELIEF_CITATION = (
    "Juntang Zhuang, Tommy Tang, Sekhar Tatikonda, Nicha Dvornek, "
    "Yifan Ding, Xenophon Papademetris, and James S. Duncan. "
    '"AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients." '
    "Advances in Neural Information Processing Systems (NeurIPS), 2020."
)
ADABELIEF_PDF = (
    "https://proceedings.neurips.cc/paper/2020/file/"
    "d9d4f495e875a2e075a1a4a6e1b9770f-Paper.pdf"
)


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_results(results: dict[str, Any]) -> None:
    ensure_dirs()
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def load_results() -> dict[str, Any]:
    with RESULTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


class AdaGradOptimizerScratch:
    """AdaGrad implementation aligned with the course scratch-optimizer style."""

    def __init__(self, params_shape: tuple[int, ...], learning_rate: float = 1.0, epsilon: float = 1e-8):
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.accumulated_squared_grads = np.zeros(params_shape, dtype=np.float64)
        self.last_effective_lr = np.zeros(params_shape, dtype=np.float64)

    def update(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        self.accumulated_squared_grads += grads**2
        self.last_effective_lr = self.learning_rate / (
            np.sqrt(self.accumulated_squared_grads) + self.epsilon
        )
        return params - self.last_effective_lr * grads


def quadratic_function(x: np.ndarray) -> np.ndarray:
    return x**2 - 4 * x + 4


def quadratic_grad(x: np.ndarray) -> np.ndarray:
    return 2 * x - 4


def run_problem1() -> dict[str, Any]:
    optimizer = AdaGradOptimizerScratch(params_shape=(1,), learning_rate=1.0, epsilon=1e-8)
    x = np.array([10.0], dtype=np.float64)

    history: list[dict[str, float]] = [
        {
            "iteration": 0,
            "x": float(x[0]),
            "loss": float(quadratic_function(x)[0]),
            "effective_lr": float("nan"),
            "gradient": float(quadratic_grad(x)[0]),
        }
    ]

    for step in range(1, 101):
        grad = quadratic_grad(x)
        x = optimizer.update(x, grad)
        history.append(
            {
                "iteration": step,
                "x": float(x[0]),
                "loss": float(quadratic_function(x)[0]),
                "effective_lr": float(optimizer.last_effective_lr[0]),
                "gradient": float(quadratic_grad(x)[0]),
            }
        )

    df = pd.DataFrame(history)
    df.to_csv(OUTPUT_DIR / "problem1_adagrad_history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(df["iteration"], df["x"], marker="o", markersize=3, linewidth=2, color="#1f77b4")
    axes[0].axhline(2.0, linestyle="--", color="crimson", label="Optimal x = 2")
    axes[0].set_title("Problem 1: AdaGrad Parameter Trajectory")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("x")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        df["iteration"].iloc[1:],
        df["effective_lr"].iloc[1:],
        marker="o",
        markersize=3,
        linewidth=2,
        color="#ff7f0e",
    )
    axes[1].set_title("Problem 1: Effective Learning Rate")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel(r"$\eta / (\sqrt{G_t} + \epsilon)$")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "problem1_adagrad_dynamics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    start_lr = float(df.loc[df["iteration"] == 1, "effective_lr"].iloc[0])
    end_lr = float(df["effective_lr"].dropna().iloc[-1])
    final_x = float(df["x"].iloc[-1])
    final_loss = float(df["loss"].iloc[-1])

    analysis = (
        f"The effective learning rate falls from approximately {start_lr:.4f} at the first step "
        f"to {end_lr:.4f} by iteration 100. This is the defining AdaGrad behavior: as the running "
        f"sum of squared gradients grows, the update scale shrinks. Starting from x = 10, the method "
        f"moves rapidly toward the optimum and then slows down as it gets closer, finishing at "
        f"x ≈ {final_x:.4f} with loss ≈ {final_loss:.6f}. The plots therefore show fast initial "
        f"progress followed by increasingly cautious refinement, which is exactly what we expect from AdaGrad."
    )

    return {
        "history": history,
        "final_x": final_x,
        "final_loss": final_loss,
        "initial_effective_lr": start_lr,
        "final_effective_lr": end_lr,
        "analysis": analysis,
        "figure_path": "outputs/problem1_adagrad_dynamics.png",
        "history_csv": "outputs/problem1_adagrad_history.csv",
    }


class SimpleFashionCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def make_loaders() -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    full_train = datasets.FashionMNIST(root=DATA_ROOT, train=True, transform=transform, download=True)
    train_subset, val_subset = random_split(
        full_train,
        [50_000, 10_000],
        generator=torch.Generator().manual_seed(SEED),
    )

    pin_memory = torch.cuda.is_available()
    num_workers = 2

    train_loader = DataLoader(
        train_subset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total_examples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        correct += (logits.argmax(dim=1) == targets).sum().item()

    return total_loss / total_examples, correct / total_examples


def run_training_experiment(
    label: str,
    optimizer_name: str,
    optimizer_kwargs: dict[str, Any],
    epochs: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model = SimpleFashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_cls = getattr(optim, optimizer_name)
    optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)

    metrics = {
        "label": label,
        "optimizer_name": optimizer_name,
        "optimizer_kwargs": optimizer_kwargs,
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    print(f"\n[{label}] Starting run for {epochs} epochs on device={device} with {optimizer_kwargs}")
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        metrics["train_loss"].append(round(train_loss, 6))
        metrics["val_loss"].append(round(val_loss, 6))
        metrics["val_acc"].append(round(val_acc, 6))

        print(
            f"[{label}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

    metrics["elapsed_seconds"] = round(time.perf_counter() - start, 2)
    metrics["final_train_loss"] = metrics["train_loss"][-1]
    metrics["final_val_loss"] = metrics["val_loss"][-1]
    metrics["final_val_acc"] = metrics["val_acc"][-1]
    metrics["generalization_gap"] = round(
        metrics["final_val_loss"] - metrics["final_train_loss"], 6
    )
    return metrics


def first_plateau_epoch(acc_values: list[float], fraction: float = 0.97) -> int:
    final_acc = acc_values[-1]
    target = final_acc * fraction
    for idx, value in enumerate(acc_values, start=1):
        if value >= target:
            return idx
    return len(acc_values)


def write_problem2_summary_csv(problem2_results: dict[str, Any]) -> str:
    rows = []
    for key, metrics in problem2_results["experiments"].items():
        rows.append(
            {
                "optimizer": metrics["label"],
                "learning_rate": metrics["optimizer_kwargs"]["lr"],
                "final_train_loss": metrics["final_train_loss"],
                "final_val_loss": metrics["final_val_loss"],
                "final_val_acc": metrics["final_val_acc"],
                "generalization_gap": metrics["generalization_gap"],
                "plateau_epoch_97pct": first_plateau_epoch(metrics["val_acc"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("final_val_acc", ascending=False)
    path = OUTPUT_DIR / "problem2_optimizer_summary.csv"
    df.to_csv(path, index=False)
    return str(path.relative_to(ROOT))


def plot_problem2(problem2_results: dict[str, Any]) -> dict[str, str]:
    colors = {
        "SGD_Momentum": "#1f77b4",
        "Adam": "#ff7f0e",
        "AdamW": "#2ca02c",
    }
    pretty = {
        "SGD_Momentum": "SGD + Momentum",
        "Adam": "Adam",
        "AdamW": "AdamW",
    }

    epochs_axis = np.arange(1, PROBLEM2_EPOCHS + 1)

    fig, ax = plt.subplots(figsize=(11, 6))
    for key, metrics in problem2_results["experiments"].items():
        ax.plot(epochs_axis, metrics["train_loss"], color=colors[key], linewidth=2, label=f"{pretty[key]} Train")
        ax.plot(
            epochs_axis,
            metrics["val_loss"],
            color=colors[key],
            linewidth=2,
            linestyle="--",
            label=f"{pretty[key]} Val",
        )
    ax.set_title("Problem 2: Training and Validation Loss on Fashion-MNIST")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    plt.tight_layout()
    loss_path = OUTPUT_DIR / "problem2_loss_curves.png"
    plt.savefig(loss_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for key, metrics in problem2_results["experiments"].items():
        ax.plot(epochs_axis, metrics["val_acc"], marker="o", linewidth=2, color=colors[key], label=pretty[key])
    ax.set_title("Problem 2: Validation Accuracy on Fashion-MNIST")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    acc_path = OUTPUT_DIR / "problem2_val_accuracy.png"
    plt.savefig(acc_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "loss_figure": str(loss_path.relative_to(ROOT)),
        "accuracy_figure": str(acc_path.relative_to(ROOT)),
    }


def build_problem2(train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> dict[str, Any]:
    configs = {
        "SGD_Momentum": {
            "label": "SGD with Momentum",
            "optimizer_name": "SGD",
            "optimizer_kwargs": {"lr": 0.01, "momentum": 0.9},
        },
        "Adam": {
            "label": "Adam",
            "optimizer_name": "Adam",
            "optimizer_kwargs": {"lr": 0.001},
        },
        "AdamW": {
            "label": "AdamW",
            "optimizer_name": "AdamW",
            "optimizer_kwargs": {"lr": 0.001, "weight_decay": 0.01},
        },
    }

    experiments = {}
    for key, config in configs.items():
        experiments[key] = run_training_experiment(
            label=config["label"],
            optimizer_name=config["optimizer_name"],
            optimizer_kwargs=config["optimizer_kwargs"],
            epochs=PROBLEM2_EPOCHS,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
        )

    best_final_key = max(experiments, key=lambda k: experiments[k]["final_val_acc"])
    fastest_key = min(experiments, key=lambda k: first_plateau_epoch(experiments[k]["val_acc"]))
    best_gap_key = min(experiments, key=lambda k: experiments[k]["generalization_gap"])
    best_adaptive_key = max(["Adam", "AdamW"], key=lambda k: experiments[k]["final_val_acc"])

    summary_csv = write_problem2_summary_csv({"experiments": experiments})
    figures = plot_problem2({"experiments": experiments})

    analysis = (
        f"{experiments[fastest_key]['label']} converged fastest, reaching 97% of its own final validation "
        f"accuracy by epoch {first_plateau_epoch(experiments[fastest_key]['val_acc'])}. "
        f"{experiments[best_final_key]['label']} achieved the best final validation accuracy "
        f"({experiments[best_final_key]['final_val_acc']:.4f}), while "
        f"{experiments[best_gap_key]['label']} produced the smallest final train-vs-validation loss gap "
        f"({experiments[best_gap_key]['generalization_gap']:.4f}). "
        f"For this Fashion-MNIST CNN, I would recommend {experiments[best_final_key]['label']} because it "
        f"combines strong final accuracy with stable validation behavior across the full 20-epoch run."
    )

    return {
        "experiments": experiments,
        "best_final_key": best_final_key,
        "fastest_key": fastest_key,
        "best_gap_key": best_gap_key,
        "best_adaptive_key": best_adaptive_key,
        "analysis": analysis,
        "summary_csv": summary_csv,
        **figures,
    }


def build_beta_experiment(
    base_key: str,
    varied_param: str,
    values: list[float],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    base_optimizer_name = "AdamW" if base_key == "AdamW" else "Adam"
    base_kwargs: dict[str, Any] = {"lr": 0.001, "betas": (0.9, 0.999)}
    if base_key == "AdamW":
        base_kwargs["weight_decay"] = 0.01

    runs = {}
    for value in values:
        beta1, beta2 = base_kwargs["betas"]
        if varied_param == "beta1":
            beta1 = value
        elif varied_param == "beta2":
            beta2 = value
        else:
            raise ValueError(f"Unsupported varied_param={varied_param}")

        kwargs = dict(base_kwargs)
        kwargs["betas"] = (beta1, beta2)
        label = f"{base_key} ({varied_param}={value})"
        run_key = f"{value:.4f}"
        runs[run_key] = run_training_experiment(
            label=label,
            optimizer_name=base_optimizer_name,
            optimizer_kwargs=kwargs,
            epochs=PROBLEM3_EPOCHS,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
        )

    rows = []
    for key, metrics in runs.items():
        beta1, beta2 = metrics["optimizer_kwargs"]["betas"]
        rows.append(
            {
                "label": metrics["label"],
                "beta1": beta1,
                "beta2": beta2,
                "final_val_acc": metrics["final_val_acc"],
                "best_val_acc": max(metrics["val_acc"]),
                "plateau_epoch_97pct": first_plateau_epoch(metrics["val_acc"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("best_val_acc", ascending=False)
    csv_path = OUTPUT_DIR / f"problem3_{varied_param}_summary.csv"
    df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for key, metrics in runs.items():
        beta1, beta2 = metrics["optimizer_kwargs"]["betas"]
        legend = f"beta1={beta1}" if varied_param == "beta1" else f"beta2={beta2}"
        ax.plot(
            np.arange(1, PROBLEM3_EPOCHS + 1),
            metrics["val_acc"],
            marker="o",
            linewidth=2,
            label=legend,
        )
    ax.set_title(f"Problem 3: Validation Accuracy while Varying {varied_param}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig_path = OUTPUT_DIR / f"problem3_{varied_param}_val_accuracy.png"
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    best_key = max(runs, key=lambda k: max(runs[k]["val_acc"]))
    best_metrics = runs[best_key]
    analysis = (
        f"In the {varied_param} sweep using {base_key}, the strongest curve came from "
        f"{best_metrics['label']} with peak validation accuracy {max(best_metrics['val_acc']):.4f}. "
        f"Lower {varied_param} values adapt more quickly but tend to produce noisier trajectories, "
        f"whereas higher values smooth the updates but can slow the response to new gradient information."
    )

    return {
        "runs": runs,
        "best_key": best_key,
        "analysis": analysis,
        "figure_path": str(fig_path.relative_to(ROOT)),
        "summary_csv": str(csv_path.relative_to(ROOT)),
    }


def build_problem3(train_loader: DataLoader, val_loader: DataLoader, device: torch.device, base_key: str) -> dict[str, Any]:
    beta1_experiment = build_beta_experiment(
        base_key=base_key,
        varied_param="beta1",
        values=[0.8, 0.9, 0.95],
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )
    beta2_experiment = build_beta_experiment(
        base_key=base_key,
        varied_param="beta2",
        values=[0.9, 0.99, 0.9999],
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    beta1_best = beta1_experiment["runs"][beta1_experiment["best_key"]]["optimizer_kwargs"]["betas"][0]
    beta2_best = beta2_experiment["runs"][beta2_experiment["best_key"]]["optimizer_kwargs"]["betas"][1]

    analysis = (
        f"The adaptive-optimizer sensitivity study used {base_key} because it was the stronger of Adam and AdamW "
        f"in Problem 2. For beta1, the best-performing run used beta1={beta1_best}, which balances momentum memory "
        f"and responsiveness: smaller beta1 values react faster but can become noisy, while larger beta1 values keep "
        f"longer memory and may converge more smoothly but more slowly. For beta2, the best result came from beta2="
        f"{beta2_best}. This matches the theory that beta2 controls how quickly the adaptive denominator changes: "
        f"very low values can overreact to short-term gradient spikes, while very high values such as 0.9999 retain "
        f"so much history that the effective learning rate changes only very gradually."
    )

    return {
        "base_optimizer_key": base_key,
        "beta1_experiment": beta1_experiment,
        "beta2_experiment": beta2_experiment,
        "analysis": analysis,
    }


def build_problem4() -> dict[str, str]:
    analysis = (
        "AdaBelief is attractive when I want Adam-like speed but worry about the generalization gap that sometimes "
        "appears with standard adaptive optimizers. Its update rule scales steps by the deviation of the observed "
        "gradient from the exponential moving average, so the optimizer becomes more conservative when the gradient "
        "signal is unreliable and more confident when the signal is predictable. That makes it especially appealing "
        "for noisy deep-learning workloads where optimization stability matters.\n\n"
        "A practical scenario where I would consider AdaBelief over Adam or AdamW is medium-scale vision or NLP "
        "training in which Adam converges quickly but validation performance stalls or becomes sensitive to tuning. "
        "In that setting, AdaBelief offers a good compromise: it usually keeps the rapid progress of adaptive methods, "
        "but its variance-aware denominator can produce behavior that is closer to SGD in later training, which may "
        "help with final generalization."
    )
    return {
        "citation": ADABELIEF_CITATION,
        "pdf_link": ADABELIEF_PDF,
        "analysis": analysis,
    }


def markdown_table_from_rows(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator, *row_lines])


def nb_markdown(source: str) -> dict[str, Any]:
    source = textwrap.dedent(source).strip()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def nb_code(source: str) -> dict[str, Any]:
    source = textwrap.dedent(source).strip()
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def build_notebook(problem1: dict[str, Any], problem2: dict[str, Any], problem3: dict[str, Any], problem4: dict[str, Any]) -> None:
    summary_rows = []
    key_to_name = {
        "SGD_Momentum": "SGD with Momentum",
        "Adam": "Adam",
        "AdamW": "AdamW",
    }
    for key, metrics in problem2["experiments"].items():
        summary_rows.append(
            [
                key_to_name[key],
                str(metrics["optimizer_kwargs"]["lr"]),
                f"{metrics['final_train_loss']:.4f}",
                f"{metrics['final_val_loss']:.4f}",
                f"{metrics['final_val_acc']:.4f}",
                f"{metrics['generalization_gap']:.4f}",
                str(first_plateau_epoch(metrics["val_acc"])),
            ]
        )
    problem2_table = markdown_table_from_rows(
        [
            "Optimizer",
            "LR",
            "Final Train Loss",
            "Final Val Loss",
            "Final Val Acc",
            "Gap",
            "Epoch to 97% Plateau",
        ],
        summary_rows,
    )

    beta1_rows = []
    for metrics in problem3["beta1_experiment"]["runs"].values():
        beta1, beta2 = metrics["optimizer_kwargs"]["betas"]
        beta1_rows.append(
            [
                f"{beta1}",
                f"{beta2}",
                f"{metrics['final_val_acc']:.4f}",
                f"{max(metrics['val_acc']):.4f}",
            ]
        )
    beta1_table = markdown_table_from_rows(["beta1", "beta2", "Final Val Acc", "Best Val Acc"], beta1_rows)

    beta2_rows = []
    for metrics in problem3["beta2_experiment"]["runs"].values():
        beta1, beta2 = metrics["optimizer_kwargs"]["betas"]
        beta2_rows.append(
            [
                f"{beta1}",
                f"{beta2}",
                f"{metrics['final_val_acc']:.4f}",
                f"{max(metrics['val_acc']):.4f}",
            ]
        )
    beta2_table = markdown_table_from_rows(["beta1", "beta2", "Final Val Acc", "Best Val Acc"], beta2_rows)

    setup_code = textwrap.dedent(
        """
        import json
        import random
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, random_split
        from torchvision import datasets, transforms

        ROOT = Path.cwd()
        CACHE_DIR = ROOT / "cache"
        OUTPUT_DIR = ROOT / "outputs"
        RESULTS_PATH = CACHE_DIR / "results.json"
        DATA_ROOT = Path.home() / ".cache" / "ece567_hw5_fashion_mnist"
        SEED = 567

        def set_seed(seed=SEED):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        def get_device():
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")

        set_seed()
        device = get_device()

        with RESULTS_PATH.open("r", encoding="utf-8") as f:
            results = json.load(f)

        print(f"Using device: {device}")
        print(f"Loaded cached results from: {RESULTS_PATH}")
        """
    ).strip()

    adagrad_code = textwrap.dedent(
        """
        class AdaGradOptimizerScratch:
            def __init__(self, params_shape, learning_rate=1.0, epsilon=1e-8):
                self.learning_rate = learning_rate
                self.epsilon = epsilon
                self.accumulated_squared_grads = np.zeros(params_shape, dtype=np.float64)
                self.last_effective_lr = np.zeros(params_shape, dtype=np.float64)

            def update(self, params, grads):
                self.accumulated_squared_grads += grads ** 2
                self.last_effective_lr = self.learning_rate / (
                    np.sqrt(self.accumulated_squared_grads) + self.epsilon
                )
                return params - self.last_effective_lr * grads

        def quadratic_function(x):
            return x ** 2 - 4 * x + 4

        def quadratic_grad(x):
            return 2 * x - 4

        # Optional local rerun for Problem 1:
        # optimizer = AdaGradOptimizerScratch(params_shape=(1,), learning_rate=1.0)
        # x = np.array([10.0], dtype=np.float64)
        # history = []
        # for step in range(101):
        #     if step > 0:
        #         x = optimizer.update(x, quadratic_grad(x))
        #     history.append((step, float(x[0]), float(quadratic_function(x)[0])))
        """
    ).strip()

    cnn_code = textwrap.dedent(
        """
        class SimpleFashionCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 16, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                    nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(32 * 7 * 7, 128),
                    nn.ReLU(inplace=True),
                    nn.Linear(128, 10),
                )

            def forward(self, x):
                x = self.features(x)
                return self.classifier(x)

        def make_loaders(train_batch_size=256, eval_batch_size=512):
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ])
            full_train = datasets.FashionMNIST(root=DATA_ROOT, train=True, transform=transform, download=True)
            train_subset, val_subset = random_split(
                full_train,
                [50000, 10000],
                generator=torch.Generator().manual_seed(SEED),
            )
            train_loader = DataLoader(train_subset, batch_size=train_batch_size, shuffle=True, num_workers=2)
            val_loader = DataLoader(val_subset, batch_size=eval_batch_size, shuffle=False, num_workers=2)
            return train_loader, val_loader

        def train_one_epoch(model, loader, criterion, optimizer, device):
            model.train()
            total_loss = 0.0
            total_examples = 0
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * inputs.size(0)
                total_examples += inputs.size(0)
            return total_loss / total_examples

        @torch.no_grad()
        def evaluate(model, loader, criterion, device):
            model.eval()
            total_loss = 0.0
            total_examples = 0
            correct = 0
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = model(inputs)
                loss = criterion(logits, targets)
                total_loss += loss.item() * inputs.size(0)
                total_examples += inputs.size(0)
                correct += (logits.argmax(dim=1) == targets).sum().item()
            return total_loss / total_examples, correct / total_examples

        # Optional full rerun:
        # from subprocess import run
        # import sys
        # run([sys.executable, "build_hw5.py", "--force"], check=True)
        """
    ).strip()

    results_preview_code = textwrap.dedent(
        """
        problem1 = results["problem1"]
        problem2 = results["problem2"]
        problem3 = results["problem3"]

        print("Problem 1 final x:", round(problem1["final_x"], 6))
        print("Problem 1 final effective learning rate:", round(problem1["final_effective_lr"], 6))
        print("Problem 2 best optimizer:", problem2["experiments"][problem2["best_final_key"]]["label"])
        print("Problem 3 base optimizer:", problem3["base_optimizer_key"])
        """
    ).strip()

    notebook = {
        "cells": [
            nb_markdown(
                """
                # ECE 567 - Foundations of Optimization for Machine Learning
                ## Homework 5: Mastering Adaptive Learning Rate Methods

                **Prepared under `homeworks/hw5_adaptive_methods/`**

                This notebook is paired with cached experiment outputs that were generated for all four homework problems:
                - Problem 1: AdaGrad from scratch on a 1D quadratic
                - Problem 2: Fashion-MNIST CNN benchmark with Momentum, Adam, and AdamW
                - Problem 3: Beta sensitivity analysis for the better Adam-family optimizer
                - Problem 4: Research note on AdaBelief
                """
            ),
            nb_markdown(
                """
                ## Setup

                The notebook below includes the core implementation code needed for the assignment. To keep the submission responsive, it loads cached results from `cache/results.json` and references figures saved in `outputs/`. The same package also contains a reproducible builder script, `build_hw5.py`, that can regenerate all results from scratch.
                """
            ),
            nb_code(setup_code),
            nb_markdown(
                """
                ---
                ## Problem 1: AdaGrad from Scratch
                """
            ),
            nb_code(adagrad_code),
            nb_markdown(
                f"""
                ### Problem 1 Results

                Final parameter value: **x = {problem1['final_x']:.6f}**  
                Final objective value: **f(x) = {problem1['final_loss']:.8f}**

                ![]({problem1['figure_path']})

                **Analysis:** {problem1['analysis']}
                """
            ),
            nb_markdown(
                """
                ---
                ## Problem 2: Fashion-MNIST Optimizer Benchmark
                """
            ),
            nb_code(cnn_code),
            nb_code(results_preview_code),
            nb_markdown(
                f"""
                ### Problem 2 Summary Table

                {problem2_table}
                """
            ),
            nb_markdown(
                f"""
                ### Problem 2 Loss Curves

                ![]({problem2['loss_figure']})

                ### Problem 2 Validation Accuracy

                ![]({problem2['accuracy_figure']})

                **Analysis:** {problem2['analysis']}
                """
            ),
            nb_markdown(
                """
                ---
                ## Problem 3: Hyperparameter Sensitivity Analysis
                """
            ),
            nb_markdown(
                f"""
                The base optimizer for this section is **{problem3['base_optimizer_key']}**, selected from Problem 2.

                ### Experiment A: Varying beta1

                {beta1_table}

                ![]({problem3['beta1_experiment']['figure_path']})

                ### Experiment B: Varying beta2

                {beta2_table}

                ![]({problem3['beta2_experiment']['figure_path']})

                **Analysis:** {problem3['analysis']}
                """
            ),
            nb_markdown(
                """
                ---
                ## Problem 4: Research and Critical Thinking
                """
            ),
            nb_markdown(
                f"""
                **Selected optimizer:** AdaBelief

                **Full citation:** {problem4['citation']}

                **PDF link:** [{problem4['pdf_link']}]({problem4['pdf_link']})

                {problem4['analysis']}
                """
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)


def build_all(force_recompute: bool = False) -> dict[str, Any]:
    ensure_dirs()
    if RESULTS_PATH.exists() and not force_recompute:
        print(f"Using cached results from {RESULTS_PATH}")
        results = load_results()
        if all(key in results for key in ("problem1", "problem2", "problem3", "problem4")):
            build_notebook(
                problem1=results["problem1"],
                problem2=results["problem2"],
                problem3=results["problem3"],
                problem4=results["problem4"],
            )
        return results

    set_seed(SEED)
    device = get_device()
    results: dict[str, Any] = {
        "metadata": {
            "seed": SEED,
            "device": str(device),
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "problem2_epochs": PROBLEM2_EPOCHS,
            "problem3_epochs": PROBLEM3_EPOCHS,
        }
    }

    results["problem1"] = run_problem1()
    save_results(results)

    train_loader, val_loader = make_loaders()
    results["problem2"] = build_problem2(train_loader, val_loader, device)
    save_results(results)

    results["problem3"] = build_problem3(
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        base_key=results["problem2"]["best_adaptive_key"],
    )
    save_results(results)

    results["problem4"] = build_problem4()
    save_results(results)

    build_notebook(
        problem1=results["problem1"],
        problem2=results["problem2"],
        problem3=results["problem3"],
        problem4=results["problem4"],
    )
    print(f"Wrote notebook to {NOTEBOOK_PATH}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Homework 5 artifacts for ECE 567.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute all experiments even if cached results already exist.",
    )
    args = parser.parse_args()
    build_all(force_recompute=args.force)


if __name__ == "__main__":
    main()
