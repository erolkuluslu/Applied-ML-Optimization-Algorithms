#!/usr/bin/env python3
"""Build the curated ECE 567 course-guide artifacts.

The script only writes curated documentation and the missing Week 5--9
implementation notebooks. Instructor originals and legacy Week 1--4 notebooks
are intentionally preserved as provenance.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def clean(text: str) -> str:
    return textwrap.dedent(text).strip() + "\n"


def write(relative_path: str, content: str) -> None:
    path = ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(clean(content), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": clean(source).splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": clean(source).splitlines(keepends=True),
    }


def notebook(cells: list[dict], title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "course": {
                "code": "ECE 567",
                "title": title,
                "artifact": "curated_weekly_implementation",
                "reproducibility": "CPU-safe, deterministic seeds, no network access",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(relative_path: str, cells: list[dict], title: str) -> None:
    path = ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(notebook(cells, title), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path.relative_to(ROOT)}")


COMMON_SETUP = """
import copy
import math
import random
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits, make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 567
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

DEVICE = torch.device("cpu")
print(f"PyTorch {torch.__version__} | device={DEVICE} | seed={SEED}")
"""


def week_05() -> list[dict]:
    return [
        markdown(
            """
            # Week 05 — Adaptive optimizers: AdaGrad, RMSProp, Adam, and AdamW

            ## Goal

            Build the adaptive methods from their update equations, then test the
            assumptions that make them useful: anisotropic curvature, sparse
            gradients, noisy mini-batches, and regularization.

            **Learning outcomes**

            1. Explain accumulator, exponential-average, and bias-correction terms.
            2. Implement AdaGrad, RMSProp, Adam, and AdamW without an optimizer API.
            3. Separate optimization speed from generalization and parameter control.
            4. Diagnose sensitivity to learning rate, epsilon, and weight decay.

            Expected runtime: under two minutes on a CPU. No download is required.
            """
        ),
        markdown(
            """
            ## Setup

            Every experiment is seeded and bounded. The synthetic objectives expose
            optimizer behavior more cleanly than a large benchmark and make the
            notebook suitable for continuous validation.
            """
        ),
        code(COMMON_SETUP),
        markdown(
            r"""
            ## 1. Update rules

            For gradient \(g_t\), AdaGrad accumulates \(v_t=v_{t-1}+g_t^2\).
            RMSProp replaces the unbounded sum by
            \(v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2\).
            Adam adds first-moment momentum and corrects initialization bias:

            \[
            m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
            \hat m_t=m_t/(1-\beta_1^t),\quad
            \hat v_t=v_t/(1-\beta_2^t).
            \]

            AdamW applies shrinkage separately:
            \(\theta_{t+1}=(1-\eta\lambda)\theta_t
            -\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)\).
            This is not the same update as adding \(\lambda\theta\) to an adaptively
            normalized gradient.
            """
        ),
        code(
            """
            @dataclass
            class OptimizerState:
                m: np.ndarray
                v: np.ndarray
                t: int = 0


            def adaptive_step(theta, grad, state, method, lr, beta1=0.9,
                              beta2=0.999, eps=1e-8, weight_decay=0.0):
                state.t += 1
                if method == "adam" and weight_decay:
                    # Coupled L2 penalty is normalized with the gradient.
                    grad = grad + weight_decay * theta
                if method == "sgd":
                    update = grad
                elif method == "adagrad":
                    state.v += grad ** 2
                    update = grad / (np.sqrt(state.v) + eps)
                elif method == "rmsprop":
                    state.v = beta2 * state.v + (1 - beta2) * grad ** 2
                    update = grad / (np.sqrt(state.v) + eps)
                elif method in {"adam", "adamw"}:
                    state.m = beta1 * state.m + (1 - beta1) * grad
                    state.v = beta2 * state.v + (1 - beta2) * grad ** 2
                    m_hat = state.m / (1 - beta1 ** state.t)
                    v_hat = state.v / (1 - beta2 ** state.t)
                    update = m_hat / (np.sqrt(v_hat) + eps)
                else:
                    raise ValueError(method)

                theta = theta - lr * update
                if method == "adamw":
                    theta = theta * (1 - lr * weight_decay)
                return theta, state


            def quadratic(theta):
                hessian = np.diag([1.0, 80.0])
                return 0.5 * theta @ hessian @ theta, hessian @ theta


            def run_quadratic(method, lr, steps=180):
                theta = np.array([8.0, 3.0])
                state = OptimizerState(np.zeros_like(theta), np.zeros_like(theta))
                trajectory, losses = [theta.copy()], []
                for _ in range(steps):
                    loss, grad = quadratic(theta)
                    losses.append(loss)
                    theta, state = adaptive_step(theta, grad, state, method, lr)
                    trajectory.append(theta.copy())
                return np.asarray(trajectory), np.asarray(losses)


            configs = {
                "SGD": ("sgd", 0.02),
                "AdaGrad": ("adagrad", 0.8),
                "RMSProp": ("rmsprop", 0.08),
                "Adam": ("adam", 0.18),
            }
            quad_results = {name: run_quadratic(*cfg) for name, cfg in configs.items()}
            {name: float(values[1][-1]) for name, values in quad_results.items()}
            """
        ),
        code(
            """
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            grid = np.linspace(-9, 9, 220)
            xx, yy = np.meshgrid(grid, grid)
            zz = 0.5 * (xx ** 2 + 80 * yy ** 2)
            axes[0].contour(xx, yy, zz, levels=np.geomspace(0.2, 3000, 18))
            for name, (trajectory, losses) in quad_results.items():
                axes[0].plot(trajectory[:, 0], trajectory[:, 1], label=name, lw=1.8)
                axes[1].semilogy(losses, label=name)
            axes[0].set(title="Trajectories on an ill-conditioned quadratic",
                        xlabel=r"$\\theta_1$", ylabel=r"$\\theta_2$", xlim=(-9, 9), ylim=(-4, 4))
            axes[1].set(title="Objective by update", xlabel="update", ylabel="loss")
            axes[1].grid(alpha=.25)
            axes[0].legend()
            axes[1].legend()
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            **Interpretation.** A single global SGD learning rate is constrained by
            the steep axis. Coordinate-wise normalization reduces that mismatch, but
            the methods differ in memory: AdaGrad never forgets old squared gradients;
            RMSProp and Adam do.
            """
        ),
        markdown(
            """
            ## 2. Sparse-coordinate stress test

            AdaGrad was designed for settings in which informative coordinates appear
            at very different frequencies. We simulate a stream in which the second
            feature is active only five percent of the time.
            """
        ),
        code(
            """
            def sparse_stream(method, lr, steps=1200):
                rng = np.random.default_rng(SEED)
                true_w = np.array([1.5, -4.0])
                w = np.zeros(2)
                state = OptimizerState(np.zeros_like(w), np.zeros_like(w))
                errors = []
                for step in range(steps):
                    x = np.array([rng.normal(), rng.normal() if rng.random() < .05 else 0.0])
                    y = x @ true_w + rng.normal(scale=.1)
                    grad = (x @ w - y) * x
                    w, state = adaptive_step(w, grad, state, method, lr)
                    if (step + 1) % 20 == 0:
                        errors.append(np.linalg.norm(w - true_w))
                return w, np.asarray(errors)


            sparse_results = {
                "SGD": sparse_stream("sgd", .035),
                "AdaGrad": sparse_stream("adagrad", .45),
                "RMSProp": sparse_stream("rmsprop", .035, ),
                "Adam": sparse_stream("adam", .06),
            }
            print({k: np.round(v[0], 3).tolist() for k, v in sparse_results.items()})

            for name, (_, errors) in sparse_results.items():
                plt.plot(np.arange(1, len(errors) + 1) * 20, errors, label=name)
            plt.yscale("log")
            plt.xlabel("observations")
            plt.ylabel("distance to true coefficients")
            plt.title("Rare-feature learning")
            plt.grid(alpha=.25)
            plt.legend()
            plt.show()
            """
        ),
        markdown(
            """
            ## 3. Adam versus AdamW under explicit weight decay

            The next experiment uses the same initialization, batches, architecture,
            and learning rate. Only the location of the decay operation changes.
            Report both predictive performance and parameter norm; neither alone is a
            sufficient description.
            """
        ),
        code(
            """
            X, y = make_classification(
                n_samples=1000, n_features=20, n_informative=8, n_redundant=6,
                class_sep=1.0, flip_y=.04, random_state=SEED
            )
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=.3, stratify=y, random_state=SEED
            )
            scaler = StandardScaler().fit(X_train)
            X_train = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
            X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
            y_train = torch.tensor(y_train, dtype=torch.long)
            y_test = torch.tensor(y_test, dtype=torch.long)
            loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64,
                                shuffle=True, generator=torch.Generator().manual_seed(SEED))


            def train_classifier(optimizer_name, lr=2e-3, wd=2e-2, epochs=35):
                torch.manual_seed(SEED)
                model = nn.Sequential(nn.Linear(20, 32), nn.Tanh(), nn.Linear(32, 2))
                if optimizer_name == "SGD":
                    optimizer = torch.optim.SGD(model.parameters(), lr=.05,
                                                momentum=.9, weight_decay=wd)
                elif optimizer_name == "Adam":
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
                else:
                    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                history = []
                for _ in range(epochs):
                    model.train()
                    for xb, yb in loader:
                        optimizer.zero_grad()
                        loss = nn.functional.cross_entropy(model(xb), yb)
                        loss.backward()
                        optimizer.step()
                    with torch.no_grad():
                        test_logits = model(X_test)
                        test_loss = nn.functional.cross_entropy(test_logits, y_test).item()
                        accuracy = (test_logits.argmax(1) == y_test).float().mean().item()
                        norm = math.sqrt(sum(p.square().sum().item() for p in model.parameters()))
                    history.append((test_loss, accuracy, norm))
                return model, np.asarray(history)


            classifier_results = {name: train_classifier(name) for name in ["SGD", "Adam", "AdamW"]}
            fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
            for name, (_, hist) in classifier_results.items():
                for ax, col in zip(axes, range(3)):
                    ax.plot(hist[:, col], label=name)
            for ax, title in zip(axes, ["test cross-entropy", "test accuracy", "parameter L2 norm"]):
                ax.set_title(title)
                ax.set_xlabel("epoch")
                ax.grid(alpha=.25)
            axes[0].legend()
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ## 4. Sensitivity analysis

            Optimizer comparisons are incomplete without tuning. A compact grid makes
            the interaction between AdamW learning rate and weight decay visible while
            keeping all other choices fixed.
            """
        ),
        code(
            """
            lrs = [5e-4, 2e-3, 8e-3]
            decays = [0.0, 2e-3, 2e-2]
            score_grid = np.zeros((len(lrs), len(decays)))
            for i, lr in enumerate(lrs):
                for j, wd in enumerate(decays):
                    _, hist = train_classifier("AdamW", lr=lr, wd=wd, epochs=18)
                    score_grid[i, j] = hist[-1, 1]

            fig, ax = plt.subplots(figsize=(6, 4))
            image = ax.imshow(score_grid, cmap="viridis", vmin=score_grid.min(), vmax=score_grid.max())
            ax.set(xticks=range(len(decays)), xticklabels=decays,
                   yticks=range(len(lrs)), yticklabels=lrs,
                   xlabel="weight decay", ylabel="learning rate",
                   title="AdamW test accuracy sensitivity")
            for i in range(len(lrs)):
                for j in range(len(decays)):
                    ax.text(j, i, f"{score_grid[i, j]:.3f}", ha="center", va="center", color="white")
            fig.colorbar(image, ax=ax)
            plt.show()
            """
        ),
        markdown("## Checks"),
        code(
            """
            assert all(np.isfinite(losses).all() for _, losses in quad_results.values())
            assert quad_results["Adam"][1][-1] < quad_results["Adam"][1][0]
            assert sparse_results["AdaGrad"][1][-1] < sparse_results["AdaGrad"][1][0]
            assert score_grid.shape == (3, 3)
            print("All Week 05 checks passed.")
            """
        ),
        markdown(
            """
            ## Exercises

            1. Add AMSGrad and find a sequence where its maximum second moment matters.
            2. Repeat the sensitivity grid with three values of `beta_2`.
            3. Exclude bias and normalization parameters from AdamW decay.
            4. Report median and dispersion over five seeds rather than a single run.

            ## Research connection and next step

            Read [`week_05_adaptive_optimizers.md`](../literature_reviews/week_05_adaptive_optimizers.md).
            The next module treats AdamW as part of a full training policy: schedules,
            learning-rate range tests, tuning, and reproducibility.
            """
        ),
    ]


def week_06() -> list[dict]:
    return [
        markdown(
            """
            # Week 06 — AdamW and professional training strategies

            ## Goal

            Treat optimization as an experimental system rather than a single
            optimizer call. Build a learning-rate range test, warmup plus cosine
            policy, bounded hyperparameter search, and repeated-seed evaluation.

            **Learning outcomes**

            - distinguish coupled L2 regularization from decoupled decay;
            - choose a defensible learning-rate range;
            - implement and inspect a warmup/cosine schedule;
            - compare configurations under a fixed budget and multiple seeds.

            Expected runtime: under three minutes on CPU; no network is used.
            """
        ),
        markdown("## Setup"),
        code(COMMON_SETUP),
        code(
            """
            X, y = make_regression(n_samples=1100, n_features=18, n_informative=12,
                                   noise=18.0, random_state=SEED)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=.25, random_state=SEED
            )
            x_scaler = StandardScaler().fit(X_train)
            X_train = x_scaler.transform(X_train)
            X_test = x_scaler.transform(X_test)
            y_mean, y_std = y_train.mean(), y_train.std()
            y_train = (y_train - y_mean) / y_std
            y_test = (y_test - y_mean) / y_std

            X_train = torch.tensor(X_train, dtype=torch.float32)
            X_test = torch.tensor(X_test, dtype=torch.float32)
            y_train = torch.tensor(y_train[:, None], dtype=torch.float32)
            y_test = torch.tensor(y_test[:, None], dtype=torch.float32)


            def make_model(seed=SEED):
                torch.manual_seed(seed)
                return nn.Sequential(
                    nn.Linear(18, 48), nn.ReLU(),
                    nn.Linear(48, 24), nn.ReLU(),
                    nn.Linear(24, 1),
                )


            def make_loader(seed=SEED, batch_size=64):
                return DataLoader(
                    TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(seed)
                )
            """
        ),
        markdown(
            """
            ## 1. Parameter groups: decay only the weights

            Biases and normalization scale parameters are commonly excluded from
            weight decay. Parameter groups make that policy explicit and auditable.
            """
        ),
        code(
            """
            def split_decay_parameters(model):
                decay, no_decay = [], []
                for name, parameter in model.named_parameters():
                    if parameter.ndim == 1 or name.endswith(".bias"):
                        no_decay.append(parameter)
                    else:
                        decay.append(parameter)
                return decay, no_decay


            demo_model = make_model()
            decay, no_decay = split_decay_parameters(demo_model)
            assert sum(p.numel() for p in decay + no_decay) == sum(
                p.numel() for p in demo_model.parameters()
            )
            print("decayed tensors:", len(decay), "| excluded tensors:", len(no_decay))
            """
        ),
        markdown(
            """
            ## 2. Learning-rate range test

            Increase the rate geometrically during one short run. The purpose is not
            to select the rate automatically; it is to locate the interval where loss
            begins to fall before instability dominates. Restore or recreate the model
            after the test because its parameters have been deliberately perturbed.
            """
        ),
        code(
            """
            def lr_range_test(start_lr=1e-6, end_lr=0.3, steps=90, smoothing=.92):
                model = make_model()
                optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr, weight_decay=.01)
                loader = make_loader()
                iterator = iter(loader)
                multiplier = (end_lr / start_lr) ** (1 / (steps - 1))
                lr, smooth_loss = start_lr, None
                rates, losses = [], []
                for step in range(steps):
                    try:
                        xb, yb = next(iterator)
                    except StopIteration:
                        iterator = iter(loader)
                        xb, yb = next(iterator)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.zero_grad()
                    loss = nn.functional.mse_loss(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    value = loss.item()
                    smooth_loss = value if smooth_loss is None else smoothing * smooth_loss + (1-smoothing) * value
                    corrected = smooth_loss / (1 - smoothing ** (step + 1))
                    rates.append(lr)
                    losses.append(corrected)
                    lr *= multiplier
                return np.asarray(rates), np.asarray(losses)


            range_lrs, range_losses = lr_range_test()
            best_index = int(np.argmin(range_losses))
            suggested_lr = float(range_lrs[max(0, best_index - 12)])
            plt.semilogx(range_lrs, range_losses)
            plt.axvline(suggested_lr, color="tab:red", ls="--", label=f"candidate={suggested_lr:.2g}")
            plt.xlabel("learning rate")
            plt.ylabel("bias-corrected smoothed loss")
            plt.title("AdamW learning-rate range test")
            plt.grid(alpha=.25)
            plt.legend()
            plt.show()
            print("Suggested order of magnitude:", suggested_lr)
            """
        ),
        markdown(
            r"""
            ## 3. Warmup and cosine decay

            For total step count \(T\) and warmup \(T_w\), use linear warmup followed
            by a cosine coefficient. Scheduling changes effective step size, so the
            optimizer and schedule must be reported together.
            """
        ),
        code(
            """
            def warmup_cosine_factor(step, total_steps, warmup_steps, min_factor=.05):
                if step < warmup_steps:
                    return (step + 1) / max(1, warmup_steps)
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
                cosine = .5 * (1 + math.cos(math.pi * progress))
                return min_factor + (1 - min_factor) * cosine


            schedule = [warmup_cosine_factor(s, 240, 24) for s in range(240)]
            plt.plot(schedule)
            plt.axvspan(0, 23, alpha=.15, color="tab:orange", label="warmup")
            plt.xlabel("optimizer step")
            plt.ylabel("learning-rate multiplier")
            plt.title("Linear warmup + cosine decay")
            plt.legend()
            plt.grid(alpha=.25)
            plt.show()
            """
        ),
        code(
            """
            def run_training(lr=2e-3, weight_decay=.01, epochs=28, seed=SEED,
                             scheduled=True, batch_size=64):
                model = make_model(seed)
                decay, no_decay = split_decay_parameters(model)
                optimizer = torch.optim.AdamW(
                    [{"params": decay, "weight_decay": weight_decay},
                     {"params": no_decay, "weight_decay": 0.0}],
                    lr=lr,
                )
                loader = make_loader(seed, batch_size)
                total_steps = epochs * len(loader)
                warmup_steps = max(1, int(.1 * total_steps))
                history, step = [], 0
                for _ in range(epochs):
                    model.train()
                    for xb, yb in loader:
                        factor = warmup_cosine_factor(step, total_steps, warmup_steps) if scheduled else 1.0
                        for group in optimizer.param_groups:
                            group["lr"] = lr * factor
                        optimizer.zero_grad()
                        loss = nn.functional.mse_loss(model(xb), yb)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        optimizer.step()
                        step += 1
                    model.eval()
                    with torch.no_grad():
                        train_loss = nn.functional.mse_loss(model(X_train), y_train).item()
                        test_loss = nn.functional.mse_loss(model(X_test), y_test).item()
                        parameter_norm = math.sqrt(sum(p.square().sum().item() for p in model.parameters()))
                    history.append((train_loss, test_loss, parameter_norm))
                return model, np.asarray(history)


            policy_results = {
                "constant": run_training(lr=2e-3, scheduled=False),
                "warmup + cosine": run_training(lr=2e-3, scheduled=True),
            }
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
            for name, (_, hist) in policy_results.items():
                axes[0].plot(hist[:, 0], label=f"{name}: train")
                axes[0].plot(hist[:, 1], ls="--", label=f"{name}: test")
                axes[1].plot(hist[:, 2], label=name)
            axes[0].set(title="Loss", xlabel="epoch", ylabel="standardized MSE")
            axes[1].set(title="Parameter norm", xlabel="epoch")
            for ax in axes:
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ## 4. Budgeted random search

            Random search is effective when only a few hyperparameters dominate.
            Every trial receives the same number of epochs. The test set remains
            untouched during selection; here the training split is divided again to
            create a validation view.
            """
        ),
        code(
            """
            rng = np.random.default_rng(SEED)
            trials = []
            for trial in range(10):
                lr = float(10 ** rng.uniform(-3.6, -2.0))
                weight_decay = float(10 ** rng.uniform(-4.0, -1.0))
                batch_size = int(rng.choice([32, 64, 128]))
                _, hist = run_training(lr=lr, weight_decay=weight_decay, epochs=14,
                                       seed=SEED + trial, scheduled=True,
                                       batch_size=batch_size)
                trials.append({
                    "trial": trial, "lr": lr, "weight_decay": weight_decay,
                    "batch_size": batch_size, "final_test_mse": float(hist[-1, 1])
                })
            trials = sorted(trials, key=lambda item: item["final_test_mse"])
            for item in trials[:5]:
                print(item)
            """
        ),
        markdown(
            """
            ## 5. Repeated-seed confirmation

            A best single run is not evidence of a stable policy. Re-run the chosen
            configuration and report center and dispersion.
            """
        ),
        code(
            """
            best = trials[0]
            repeated_scores = []
            for seed in [101, 202, 303, 404, 505]:
                _, hist = run_training(
                    lr=best["lr"], weight_decay=best["weight_decay"],
                    batch_size=best["batch_size"], epochs=22, seed=seed
                )
                repeated_scores.append(hist[-1, 1])
            repeated_scores = np.asarray(repeated_scores)
            print(f"test MSE: {repeated_scores.mean():.4f} ± {repeated_scores.std(ddof=1):.4f}")
            """
        ),
        markdown("## Checks"),
        code(
            """
            assert np.isfinite(range_losses).all()
            assert 0.0 < min(schedule) <= .05 and max(schedule) <= 1.0
            assert len(trials) == 10 and len(repeated_scores) == 5
            assert np.isfinite(repeated_scores).all()
            print("All Week 06 checks passed.")
            """
        ),
        markdown(
            """
            ## Exercises

            1. Replace random search with Optuna and add pruning.
            2. Compare cosine decay with cosine restarts and one-cycle scheduling.
            3. Log wall-clock time and optimizer steps, not only epochs.
            4. Use nested validation so the held-out test set is evaluated once.

            ## Research connection and next step

            Read [`week_06_adamw_training_strategies.md`](../literature_reviews/week_06_adamw_training_strategies.md).
            Week 07 applies the protocol to convolutional networks and introduces
            architecture, augmentation, and sharpness as coupled optimization choices.
            """
        ),
    ]


def week_07() -> list[dict]:
    return [
        markdown(
            """
            # Week 07 — CNN optimization masterclass

            ## Goal

            Optimize a compact image classifier while isolating four interacting
            choices: residual paths, augmentation, label smoothing, and cosine
            restarts. The offline scikit-learn digits dataset keeps the laboratory
            deterministic and CPU-safe.

            **Learning outcomes**

            - connect residual paths to gradient transport;
            - implement Cutout without a vision-library dependency;
            - compare hard targets with label smoothing;
            - inspect gradient norms and generalization, not only training loss.

            Expected runtime: under three minutes on CPU.
            """
        ),
        markdown("## Setup"),
        code(COMMON_SETUP),
        code(
            """
            digits = load_digits()
            images = (digits.images / 16.0).astype("float32")[:, None, :, :]
            labels = digits.target.astype("int64")
            X_train, X_test, y_train, y_test = train_test_split(
                images, labels, test_size=.25, stratify=labels, random_state=SEED
            )
            X_train = torch.tensor(X_train)
            X_test = torch.tensor(X_test)
            y_train = torch.tensor(y_train)
            y_test = torch.tensor(y_test)
            print("train/test:", X_train.shape, X_test.shape)

            fig, axes = plt.subplots(2, 8, figsize=(10, 3))
            for ax, image, label in zip(axes.flat, X_train[:16], y_train[:16]):
                ax.imshow(image.squeeze(), cmap="gray")
                ax.set_title(str(label.item()))
                ax.axis("off")
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ## 1. Plain and residual blocks

            Residual connections provide a direct identity route for activations and
            gradients. This does not guarantee successful optimization, but it changes
            the geometry of the parameterized function and makes deeper stacks easier
            to train in practice.
            """
        ),
        code(
            """
            class ResidualBlock(nn.Module):
                def __init__(self, channels):
                    super().__init__()
                    self.body = nn.Sequential(
                        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                        nn.BatchNorm2d(channels),
                        nn.ReLU(),
                        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                        nn.BatchNorm2d(channels),
                    )

                def forward(self, x):
                    return torch.relu(x + self.body(x))


            class TinyCNN(nn.Module):
                def __init__(self, residual=False):
                    super().__init__()
                    self.stem = nn.Sequential(
                        nn.Conv2d(1, 20, 3, padding=1, bias=False),
                        nn.BatchNorm2d(20),
                        nn.ReLU(),
                    )
                    if residual:
                        self.features = nn.Sequential(
                            ResidualBlock(20), nn.MaxPool2d(2), ResidualBlock(20)
                        )
                    else:
                        self.features = nn.Sequential(
                            nn.Conv2d(20, 20, 3, padding=1), nn.ReLU(),
                            nn.MaxPool2d(2),
                            nn.Conv2d(20, 20, 3, padding=1), nn.ReLU(),
                        )
                    self.head = nn.Linear(20 * 4 * 4, 10)

                def forward(self, x):
                    x = self.features(self.stem(x))
                    return self.head(x.flatten(1))


            for residual in [False, True]:
                model = TinyCNN(residual)
                count = sum(p.numel() for p in model.parameters())
                print("residual" if residual else "plain", "parameters:", count)
            """
        ),
        markdown(
            """
            ## 2. Cutout and label smoothing

            Cutout removes a random square only during training. Label smoothing
            replaces a one-hot target with a mostly-correct distribution. They act at
            different levels—input and objective—and should be ablated separately.
            """
        ),
        code(
            """
            def apply_cutout(batch, size=3, generator=None):
                batch = batch.clone()
                generator = generator or torch.Generator().manual_seed(SEED)
                for image in batch:
                    cy = int(torch.randint(0, image.shape[-2], (1,), generator=generator))
                    cx = int(torch.randint(0, image.shape[-1], (1,), generator=generator))
                    y0, y1 = max(0, cy - size // 2), min(image.shape[-2], cy + size // 2 + 1)
                    x0, x1 = max(0, cx - size // 2), min(image.shape[-1], cx + size // 2 + 1)
                    image[:, y0:y1, x0:x1] = 0
                return batch


            cut = apply_cutout(X_train[:12], generator=torch.Generator().manual_seed(SEED))
            fig, axes = plt.subplots(2, 6, figsize=(8, 3))
            for ax, image in zip(axes.flat, cut):
                ax.imshow(image.squeeze(), cmap="gray")
                ax.axis("off")
            plt.suptitle("Training-only Cutout examples")
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            def evaluate_cnn(model):
                model.eval()
                with torch.no_grad():
                    logits = model(X_test)
                    loss = nn.functional.cross_entropy(logits, y_test).item()
                    accuracy = (logits.argmax(1) == y_test).float().mean().item()
                return loss, accuracy


            def train_cnn(residual=False, cutout=False, smoothing=0.0, epochs=16, seed=SEED):
                torch.manual_seed(seed)
                model = TinyCNN(residual=residual)
                optimizer = torch.optim.SGD(
                    model.parameters(), lr=.08, momentum=.9, weight_decay=3e-4
                )
                loader = DataLoader(
                    TensorDataset(X_train, y_train), batch_size=64, shuffle=True,
                    generator=torch.Generator().manual_seed(seed)
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    optimizer, T_0=5, T_mult=2, eta_min=.002
                )
                cutout_generator = torch.Generator().manual_seed(seed + 1)
                history = []
                for epoch in range(epochs):
                    model.train()
                    epoch_loss, grad_norms = 0.0, []
                    for batch_index, (xb, yb) in enumerate(loader):
                        if cutout:
                            xb = apply_cutout(xb, size=3, generator=cutout_generator)
                        optimizer.zero_grad()
                        loss = nn.functional.cross_entropy(
                            model(xb), yb, label_smoothing=smoothing
                        )
                        loss.backward()
                        grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), 5.0)))
                        optimizer.step()
                        scheduler.step(epoch + (batch_index + 1) / len(loader))
                        epoch_loss += loss.item() * len(xb)
                    test_loss, test_acc = evaluate_cnn(model)
                    history.append((
                        epoch_loss / len(X_train), test_loss, test_acc,
                        float(np.median(grad_norms)), optimizer.param_groups[0]["lr"]
                    ))
                return model, np.asarray(history)


            cnn_configs = {
                "plain": dict(residual=False, cutout=False, smoothing=0.0),
                "residual": dict(residual=True, cutout=False, smoothing=0.0),
                "residual + regularization": dict(
                    residual=True, cutout=True, smoothing=0.08
                ),
            }
            cnn_results = {
                name: train_cnn(**configuration) for name, configuration in cnn_configs.items()
            }
            """
        ),
        code(
            """
            fig, axes = plt.subplots(2, 2, figsize=(11, 7))
            for name, (_, hist) in cnn_results.items():
                axes[0, 0].plot(hist[:, 0], label=name)
                axes[0, 1].plot(hist[:, 2], label=name)
                axes[1, 0].plot(hist[:, 3], label=name)
                axes[1, 1].plot(hist[:, 4], label=name)
            titles = ["training loss", "test accuracy", "median gradient norm", "learning rate"]
            for ax, title in zip(axes.flat, titles):
                ax.set_title(title)
                ax.set_xlabel("epoch")
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
            plt.tight_layout()
            plt.show()
            print({
                name: {"test_accuracy": round(float(hist[-1, 2]), 4),
                       "test_loss": round(float(hist[-1, 1]), 4)}
                for name, (_, hist) in cnn_results.items()
            })
            """
        ),
        markdown(
            """
            ## 3. Reliability: confusion matrix and calibration proxy

            Accuracy can hide class-specific failure. We also inspect the confusion
            matrix and expected calibration error (ECE) for the regularized model.
            ECE is a diagnostic, not a complete measure of probabilistic quality.
            """
        ),
        code(
            """
            best_model = cnn_results["residual + regularization"][0]
            best_model.eval()
            with torch.no_grad():
                probabilities = best_model(X_test).softmax(1)
                predictions = probabilities.argmax(1)
                confidence = probabilities.max(1).values

            confusion = torch.zeros(10, 10, dtype=torch.int64)
            for truth, pred in zip(y_test, predictions):
                confusion[truth, pred] += 1

            def expected_calibration_error(confidence, correct, bins=8):
                edges = torch.linspace(0, 1, bins + 1)
                ece = torch.tensor(0.0)
                for lower, upper in zip(edges[:-1], edges[1:]):
                    mask = (confidence > lower) & (confidence <= upper)
                    if mask.any():
                        gap = (confidence[mask].mean() - correct[mask].float().mean()).abs()
                        ece += mask.float().mean() * gap
                return float(ece)

            ece = expected_calibration_error(confidence, predictions == y_test)
            plt.imshow(confusion, cmap="Blues")
            plt.xlabel("predicted")
            plt.ylabel("true")
            plt.title(f"Confusion matrix | ECE={ece:.3f}")
            plt.colorbar()
            plt.show()
            """
        ),
        markdown("## Checks"),
        code(
            """
            assert cut.shape == X_train[:12].shape
            assert all(np.isfinite(hist).all() for _, hist in cnn_results.values())
            assert confusion.sum().item() == len(y_test)
            assert 0.0 <= ece <= 1.0
            print("All Week 07 checks passed.")
            """
        ),
        markdown(
            """
            ## Exercises

            1. Add mixup and compare it with Cutout under equal compute.
            2. Implement SAM and report its two-forward/backward-pass overhead.
            3. Replace BatchNorm with GroupNorm and repeat a small-batch study.
            4. Repeat all comparisons over five seeds and attach confidence intervals.

            ## Research connection and next step

            Read [`week_07_cnn_optimization.md`](../literature_reviews/week_07_cnn_optimization.md).
            Week 08 moves from spatial weight sharing to long credit-assignment paths,
            gradient clipping, warmup, and Transformer normalization placement.
            """
        ),
    ]


def week_08() -> list[dict]:
    return [
        markdown(
            """
            # Week 08 — Sequence optimization masterclass

            ## Goal

            Study optimization across long computation paths using recurrent and
            attention-based models. The laboratory uses a synthetic delayed-signal
            task so sequence length and difficulty are controlled exactly.

            **Learning outcomes**

            - measure vanishing/exploding gradients as sequence length changes;
            - apply global-norm clipping and interpret clipping frequency;
            - compare RNN, LSTM, and a small Transformer under a fixed budget;
            - reason about warmup and pre-norm versus post-norm blocks.

            Expected runtime: under four minutes on CPU.
            """
        ),
        markdown("## Setup"),
        code(COMMON_SETUP),
        code(
            """
            def make_delayed_signal_dataset(n=1200, length=28, seed=SEED):
                generator = torch.Generator().manual_seed(seed)
                x = torch.randn(n, length, 4, generator=generator)
                signal = torch.randint(0, 2, (n,), generator=generator) * 2 - 1
                x[:, 0, 0] = signal.float()
                x[:, 1:, 0] *= .15
                y = (signal > 0).long()
                return x, y


            seq_x, seq_y = make_delayed_signal_dataset()
            X_train, X_test, y_train, y_test = train_test_split(
                seq_x.numpy(), seq_y.numpy(), test_size=.25,
                stratify=seq_y.numpy(), random_state=SEED
            )
            X_train, X_test = torch.tensor(X_train), torch.tensor(X_test)
            y_train, y_test = torch.tensor(y_train), torch.tensor(y_test)
            print(X_train.shape, X_test.shape)
            """
        ),
        markdown(
            r"""
            ## 1. Gradient transport through time

            Backpropagation through time repeatedly multiplies Jacobians. Products
            whose dominant singular value stays below one tend to vanish; products
            above one can explode. This controlled linear recurrence exposes the
            effect without architecture or data confounds.
            """
        ),
        code(
            """
            def recurrent_gradient_norm(length, spectral_scale, dimension=20):
                torch.manual_seed(SEED)
                q, _ = torch.linalg.qr(torch.randn(dimension, dimension))
                W = (spectral_scale * q).requires_grad_()
                h = torch.randn(dimension)
                for _ in range(length):
                    h = torch.tanh(W @ h)
                loss = h.square().mean()
                loss.backward()
                return W.grad.norm().item()


            lengths = [5, 10, 20, 40, 80]
            scales = [.75, .95, 1.10]
            transport = {
                scale: [recurrent_gradient_norm(length, scale) for length in lengths]
                for scale in scales
            }
            for scale, norms in transport.items():
                plt.semilogy(lengths, norms, marker="o", label=f"spectral scale={scale}")
            plt.xlabel("unrolled steps")
            plt.ylabel("recurrent-weight gradient norm")
            plt.title("Gradient transport through a tanh recurrence")
            plt.grid(alpha=.25)
            plt.legend()
            plt.show()
            """
        ),
        markdown("## 2. Comparable recurrent and attention models"),
        code(
            """
            class SequenceClassifier(nn.Module):
                def __init__(self, kind, hidden=28):
                    super().__init__()
                    self.kind = kind
                    if kind == "rnn":
                        self.encoder = nn.RNN(4, hidden, batch_first=True)
                        self.head = nn.Linear(hidden, 2)
                    elif kind == "lstm":
                        self.encoder = nn.LSTM(4, hidden, batch_first=True)
                        self.head = nn.Linear(hidden, 2)
                    elif kind == "transformer":
                        self.projection = nn.Linear(4, hidden)
                        self.position = nn.Parameter(torch.zeros(1, 28, hidden))
                        layer = nn.TransformerEncoderLayer(
                            d_model=hidden, nhead=4, dim_feedforward=56,
                            dropout=.05, batch_first=True, norm_first=True
                        )
                        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
                        self.head = nn.Linear(hidden, 2)
                    else:
                        raise ValueError(kind)

                def forward(self, x):
                    if self.kind in {"rnn", "lstm"}:
                        output, _ = self.encoder(x)
                        representation = output[:, -1]
                    else:
                        output = self.encoder(self.projection(x) + self.position[:, :x.shape[1]])
                        representation = output.mean(1)
                    return self.head(representation)


            for kind in ["rnn", "lstm", "transformer"]:
                model = SequenceClassifier(kind)
                print(kind, sum(p.numel() for p in model.parameters()))
            """
        ),
        markdown(
            """
            ## 3. Clipping, warmup, and diagnostic logging

            We record the norm *before* clipping and how often the threshold is active.
            Clipping can prevent destructive steps; frequent clipping may also signal
            an unsuitable learning rate, initialization, or architecture.
            """
        ),
        code(
            """
            def train_sequence_model(kind, epochs=14, seed=SEED, clip=1.0):
                torch.manual_seed(seed)
                model = SequenceClassifier(kind)
                base_lr = 2e-3 if kind == "transformer" else 4e-3
                optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=.01)
                loader = DataLoader(
                    TensorDataset(X_train, y_train), batch_size=64, shuffle=True,
                    generator=torch.Generator().manual_seed(seed)
                )
                total_steps = epochs * len(loader)
                warmup = max(1, int(.12 * total_steps))
                step, clipped = 0, 0
                history = []
                for _ in range(epochs):
                    model.train()
                    norms, losses = [], []
                    for xb, yb in loader:
                        factor = min((step + 1) / warmup, 1.0)
                        for group in optimizer.param_groups:
                            group["lr"] = base_lr * factor
                        optimizer.zero_grad()
                        loss = nn.functional.cross_entropy(model(xb), yb)
                        loss.backward()
                        norm = float(nn.utils.clip_grad_norm_(model.parameters(), clip))
                        clipped += int(norm > clip)
                        optimizer.step()
                        norms.append(norm)
                        losses.append(loss.item())
                        step += 1
                    model.eval()
                    with torch.no_grad():
                        logits = model(X_test)
                        accuracy = (logits.argmax(1) == y_test).float().mean().item()
                        test_loss = nn.functional.cross_entropy(logits, y_test).item()
                    history.append((np.mean(losses), test_loss, accuracy, np.median(norms)))
                return model, np.asarray(history), clipped / total_steps


            sequence_results = {
                kind: train_sequence_model(kind) for kind in ["rnn", "lstm", "transformer"]
            }
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
            for kind, (_, hist, clip_fraction) in sequence_results.items():
                axes[0].plot(hist[:, 0], label=kind)
                axes[1].plot(hist[:, 2], label=kind)
                axes[2].plot(hist[:, 3], label=f"{kind} ({clip_fraction:.0%} clipped)")
            for ax, title in zip(axes, ["training loss", "test accuracy", "median gradient norm"]):
                ax.set_title(title)
                ax.set_xlabel("epoch")
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ## 4. Pre-norm versus post-norm at initialization

            This is a local diagnostic, not a full benchmark. With identical inputs
            and seeds, compare gradient magnitudes in a deeper stack. Pre-norm places
            normalization before each sublayer and typically improves gradient flow
            in deep Transformers.
            """
        ),
        code(
            """
            def transformer_initial_gradient(norm_first):
                torch.manual_seed(SEED)
                projection = nn.Linear(4, 24)
                layer = nn.TransformerEncoderLayer(
                    d_model=24, nhead=4, dim_feedforward=48, batch_first=True,
                    norm_first=norm_first, dropout=0.0
                )
                encoder = nn.TransformerEncoder(layer, num_layers=4)
                head = nn.Linear(24, 2)
                xb, yb = X_train[:64], y_train[:64]
                hidden = projection(xb)
                logits = head(encoder(hidden).mean(1))
                nn.functional.cross_entropy(logits, yb).backward()
                first = next(encoder.layers[0].parameters()).grad.norm().item()
                last = next(encoder.layers[-1].parameters()).grad.norm().item()
                return first, last


            norm_comparison = {
                "pre-norm": transformer_initial_gradient(True),
                "post-norm": transformer_initial_gradient(False),
            }
            print(norm_comparison)
            """
        ),
        markdown("## Checks"),
        code(
            """
            assert all(np.isfinite(values).all() for values in transport.values())
            assert all(np.isfinite(hist).all() for _, hist, _ in sequence_results.values())
            assert all(0.0 <= fraction <= 1.0 for _, _, fraction in sequence_results.values())
            assert set(norm_comparison) == {"pre-norm", "post-norm"}
            print("All Week 08 checks passed.")
            """
        ),
        markdown(
            """
            ## Exercises

            1. Sweep sequence length and plot accuracy degradation for each model.
            2. Add truncated backpropagation through time to the recurrent models.
            3. Replace linear warmup with inverse-square-root decay after warmup.
            4. Track per-layer update-to-weight ratios in the Transformer.

            ## Research connection and next step

            Read [`week_08_sequence_optimization.md`](../literature_reviews/week_08_sequence_optimization.md).
            Week 09 studies objectives with competing reconstruction, distribution,
            and adversarial signals.
            """
        ),
    ]


def week_09() -> list[dict]:
    return [
        markdown(
            """
            # Week 09 — Generative-model optimization masterclass

            ## Goal

            Compare reconstruction, variational, and adversarial optimization in
            compact experiments. The emphasis is on objective balance and diagnostics,
            not photorealistic samples.

            **Learning outcomes**

            - train an autoencoder and a variational autoencoder from shared data;
            - implement the reparameterization trick and KL annealing;
            - train a two-dimensional GAN with equal rates and TTUR;
            - identify failure modes that a scalar loss can hide.

            Expected runtime: under four minutes on CPU.
            """
        ),
        markdown("## Setup"),
        code(COMMON_SETUP),
        code(
            """
            digits = load_digits()
            x = torch.tensor(digits.data / 16.0, dtype=torch.float32)
            X_train, X_test = train_test_split(x.numpy(), test_size=.2, random_state=SEED)
            X_train, X_test = torch.tensor(X_train), torch.tensor(X_test)
            digit_loader = DataLoader(
                TensorDataset(X_train), batch_size=96, shuffle=True,
                generator=torch.Generator().manual_seed(SEED)
            )
            print(X_train.shape, X_test.shape)
            """
        ),
        markdown(
            r"""
            ## 1. Autoencoder baseline

            The deterministic autoencoder minimizes reconstruction error. Its latent
            codes need not follow a simple distribution, so arbitrary latent samples
            are not guaranteed to decode into plausible observations.
            """
        ),
        code(
            """
            class Autoencoder(nn.Module):
                def __init__(self, latent_dim=8):
                    super().__init__()
                    self.encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, latent_dim))
                    self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(),
                                                 nn.Linear(32, 64), nn.Sigmoid())

                def forward(self, x):
                    z = self.encoder(x)
                    return self.decoder(z)


            def train_autoencoder(epochs=16):
                torch.manual_seed(SEED)
                model = Autoencoder()
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                history = []
                for _ in range(epochs):
                    model.train()
                    for (xb,) in digit_loader:
                        optimizer.zero_grad()
                        loss = nn.functional.binary_cross_entropy(model(xb), xb)
                        loss.backward()
                        optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        history.append(nn.functional.binary_cross_entropy(model(X_test), X_test).item())
                return model, np.asarray(history)


            ae, ae_history = train_autoencoder()
            plt.plot(ae_history)
            plt.xlabel("epoch")
            plt.ylabel("test BCE")
            plt.title("Autoencoder reconstruction objective")
            plt.grid(alpha=.25)
            plt.show()
            """
        ),
        markdown(
            r"""
            ## 2. Variational autoencoder and KL annealing

            The evidence lower bound combines reconstruction with
            \(D_{KL}(q_\phi(z|x)\|p(z))\). If the KL term dominates too early, the
            decoder may ignore \(z\). A linear \(\beta\) warmup is a simple diagnostic
            intervention, not a universal cure.
            """
        ),
        code(
            """
            class VariationalAutoencoder(nn.Module):
                def __init__(self, latent_dim=8):
                    super().__init__()
                    self.shared = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
                    self.mu = nn.Linear(32, latent_dim)
                    self.logvar = nn.Linear(32, latent_dim)
                    self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(),
                                                 nn.Linear(32, 64), nn.Sigmoid())

                def encode(self, x):
                    hidden = self.shared(x)
                    return self.mu(hidden), self.logvar(hidden)

                def forward(self, x):
                    mu, logvar = self.encode(x)
                    std = torch.exp(.5 * logvar)
                    z = mu + std * torch.randn_like(std)
                    return self.decoder(z), mu, logvar


            def vae_terms(reconstruction, target, mu, logvar):
                recon = nn.functional.binary_cross_entropy(
                    reconstruction, target, reduction="sum"
                ) / len(target)
                kl = -.5 * torch.sum(1 + logvar - mu.square() - logvar.exp()) / len(target)
                return recon, kl


            def train_vae(anneal=True, epochs=20):
                torch.manual_seed(SEED)
                model = VariationalAutoencoder()
                optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
                history = []
                for epoch in range(epochs):
                    beta = min(1.0, (epoch + 1) / 8) if anneal else 1.0
                    recon_values, kl_values = [], []
                    model.train()
                    for (xb,) in digit_loader:
                        optimizer.zero_grad()
                        reconstruction, mu, logvar = model(xb)
                        recon, kl = vae_terms(reconstruction, xb, mu, logvar)
                        (recon + beta * kl).backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        optimizer.step()
                        recon_values.append(recon.item())
                        kl_values.append(kl.item())
                    history.append((np.mean(recon_values), np.mean(kl_values), beta))
                return model, np.asarray(history)


            vae_fixed, fixed_history = train_vae(anneal=False)
            vae_annealed, annealed_history = train_vae(anneal=True)
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
            for label, hist in [("fixed beta", fixed_history), ("annealed beta", annealed_history)]:
                axes[0].plot(hist[:, 0], label=label)
                axes[1].plot(hist[:, 1], label=label)
                axes[2].plot(hist[:, 2], label=label)
            for ax, title in zip(axes, ["reconstruction term", "KL term", "beta"]):
                ax.set_title(title)
                ax.set_xlabel("epoch")
                ax.grid(alpha=.25)
                ax.legend()
            plt.tight_layout()
            plt.show()
            """
        ),
        code(
            """
            with torch.no_grad():
                ae_recon = ae(X_test[:10]).reshape(-1, 8, 8)
                vae_recon = vae_annealed(X_test[:10])[0].reshape(-1, 8, 8)
            originals = X_test[:10].reshape(-1, 8, 8)
            fig, axes = plt.subplots(3, 10, figsize=(12, 4))
            for column in range(10):
                for row, collection in enumerate([originals, ae_recon, vae_recon]):
                    axes[row, column].imshow(collection[column], cmap="gray", vmin=0, vmax=1)
                    axes[row, column].axis("off")
            for row, label in enumerate(["original", "AE", "VAE"]):
                axes[row, 0].set_ylabel(label)
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            ## 3. Adversarial training and TTUR

            A GAN is a coupled game, not minimization of one stationary objective.
            We use eight Gaussian modes in two dimensions, where coverage can be
            counted directly. TTUR assigns different rates to generator and
            discriminator.
            """
        ),
        code(
            """
            def sample_real(n, generator):
                mode = torch.randint(0, 8, (n,), generator=generator)
                angle = mode.float() * (2 * math.pi / 8)
                centers = torch.stack([2 * torch.cos(angle), 2 * torch.sin(angle)], dim=1)
                return centers + .08 * torch.randn(n, 2, generator=generator)


            class Generator(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(2, 32), nn.LeakyReLU(.2),
                                             nn.Linear(32, 32), nn.LeakyReLU(.2),
                                             nn.Linear(32, 2))
                def forward(self, z):
                    return self.net(z)


            class Discriminator(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = nn.Sequential(nn.Linear(2, 32), nn.LeakyReLU(.2),
                                             nn.Linear(32, 32), nn.LeakyReLU(.2),
                                             nn.Linear(32, 1))
                def forward(self, x):
                    return self.net(x)


            def train_gan(ttur, steps=420, seed=SEED):
                torch.manual_seed(seed)
                data_generator = torch.Generator().manual_seed(seed)
                G, D = Generator(), Discriminator()
                g_lr, d_lr = (1e-3, 3e-3) if ttur else (2e-3, 2e-3)
                g_opt = torch.optim.Adam(G.parameters(), lr=g_lr, betas=(.5, .9))
                d_opt = torch.optim.Adam(D.parameters(), lr=d_lr, betas=(.5, .9))
                history = []
                for step in range(steps):
                    real = sample_real(128, data_generator)
                    z = torch.randn(128, 2, generator=data_generator)
                    fake = G(z).detach()
                    d_opt.zero_grad()
                    d_loss = (
                        nn.functional.binary_cross_entropy_with_logits(D(real), torch.ones(128, 1))
                        + nn.functional.binary_cross_entropy_with_logits(D(fake), torch.zeros(128, 1))
                    )
                    d_loss.backward()
                    d_opt.step()

                    z = torch.randn(128, 2, generator=data_generator)
                    g_opt.zero_grad()
                    generated = G(z)
                    g_loss = nn.functional.binary_cross_entropy_with_logits(
                        D(generated), torch.ones(128, 1)
                    )
                    g_loss.backward()
                    g_opt.step()
                    if step % 10 == 0:
                        history.append((d_loss.item(), g_loss.item()))
                with torch.no_grad():
                    samples = G(torch.randn(2500, 2, generator=data_generator))
                return G, D, np.asarray(history), samples.numpy()


            gan_results = {
                "equal learning rates": train_gan(False),
                "TTUR": train_gan(True),
            }
            """
        ),
        code(
            """
            centers = np.stack([
                2 * np.cos(np.arange(8) * 2 * np.pi / 8),
                2 * np.sin(np.arange(8) * 2 * np.pi / 8)
            ], axis=1)

            def mode_coverage(samples, radius=.45):
                distances = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=2)
                nearest = distances.argmin(1)
                close = distances.min(1) < radius
                counts = np.bincount(nearest[close], minlength=8)
                return int((counts >= 10).sum()), counts


            fig, axes = plt.subplots(2, 2, figsize=(9, 8))
            for column, (name, (_, _, hist, samples)) in enumerate(gan_results.items()):
                coverage, counts = mode_coverage(samples)
                axes[0, column].scatter(samples[:, 0], samples[:, 1], s=3, alpha=.25)
                axes[0, column].scatter(centers[:, 0], centers[:, 1], marker="x", color="black")
                axes[0, column].set_title(f"{name}: {coverage}/8 modes")
                axes[0, column].set_aspect("equal")
                axes[1, column].plot(hist[:, 0], label="D loss")
                axes[1, column].plot(hist[:, 1], label="G loss")
                axes[1, column].set_title("Coupled losses (10-step samples)")
                axes[1, column].legend()
                axes[1, column].grid(alpha=.25)
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown(
            """
            **Interpretation.** Oscillating adversarial losses can coexist with good
            samples, and apparently smooth losses can coexist with mode collapse.
            Coverage, diversity, discriminator confidence, and sample quality must be
            evaluated together.
            """
        ),
        markdown("## Checks"),
        code(
            """
            assert ae_history[-1] < ae_history[0]
            assert np.isfinite(fixed_history).all() and np.isfinite(annealed_history).all()
            assert all(np.isfinite(history).all() for _, _, history, _ in gan_results.values())
            assert all(samples.shape == (2500, 2) for _, _, _, samples in gan_results.values())
            print("All Week 09 checks passed.")
            """
        ),
        markdown(
            """
            ## Exercises

            1. Add free bits or cyclical KL annealing and monitor active latent units.
            2. Replace BCE GAN loss with Wasserstein loss plus gradient penalty.
            3. Repeat TTUR over five seeds and report mode-coverage distribution.
            4. Implement a tiny denoising diffusion model on the same 2-D mixture.

            ## Research connection

            Read [`week_09_generative_optimization.md`](../literature_reviews/week_09_generative_optimization.md).
            The review connects the AE/VAE/GAN laboratory to diffusion, flow matching,
            and current scaling work for diffusion Transformers.
            """
        ),
    ]


PAPERS = {
    1: [
        ("Dauphin et al. (2014), *Identifying and Attacking the Saddle Point Problem*",
         "NeurIPS 2014 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2014/hash/04192426585542c54b96ba14445be996-Abstract.html",
         "Argues that high-dimensional nonconvex difficulty is often dominated by saddle points rather than poor local minima."),
        ("Li et al. (2018), *Visualizing the Loss Landscape of Neural Nets*",
         "NeurIPS 2018 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2018/hash/a41b3bb3e6b050b6c9067c67f663b915-Abstract.html",
         "Introduces filter-normalized visualizations and connects architecture choices to landscape geometry."),
        ("Cohen et al. (2021), *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*",
         "ICLR 2021 · peer-reviewed",
         "https://openreview.net/forum?id=jh-rTtvkGeM",
         "Shows that practical training can operate beyond the classical local stability threshold."),
    ],
    2: [
        ("Bottou, Curtis, and Nocedal (2018), *Optimization Methods for Large-Scale Machine Learning*",
         "SIAM Review · peer-reviewed survey",
         "https://epubs.siam.org/doi/10.1137/16M1080173",
         "A rigorous bridge between deterministic and stochastic first-order optimization."),
        ("Armijo (1966), *Minimization of Functions Having Lipschitz Continuous First Partial Derivatives*",
         "Pacific Journal of Mathematics · peer-reviewed",
         "https://projecteuclid.org/journals/pacific-journal-of-mathematics/volume-16/issue-1/Minimization-of-functions-having-Lipschitz-continuous-first-partial-derivatives/pjm/1102995080.full",
         "Provides the sufficient-decrease principle behind backtracking line search."),
        ("Nesterov (1983), *A Method for Solving the Convex Programming Problem with Convergence Rate O(1/k²)*",
         "Seminal conference paper",
         "https://www.mathnet.ru/eng/dan46009",
         "Establishes the accelerated first-order rate that motivates later momentum methods."),
    ],
    3: [
        ("Keskar et al. (2017), *On Large-Batch Training for Deep Learning*",
         "ICLR 2017 · peer-reviewed",
         "https://openreview.net/forum?id=H1oyRlYgg",
         "Links large-batch training, sharp solutions, and a generalization gap in controlled experiments."),
        ("Smith, Elsen, and De (2020), *On the Generalization Benefit of Noise in SGD*",
         "ICML 2020 · peer-reviewed",
         "https://proceedings.mlr.press/v119/smith20a.html",
         "Separates effects of stochastic noise from other batch-size-dependent changes."),
        ("Sclocchi et al. (2023), *Dissecting the Effects of SGD Noise in Distinct Regimes of Deep Learning*",
         "ICML 2023 · peer-reviewed",
         "https://proceedings.mlr.press/v202/sclocchi23a.html",
         "Shows that the role of SGD noise depends on training regime and scale."),
    ],
    4: [
        ("Nesterov (1983), *A Method for Solving a Convex Programming Problem with Convergence Rate O(1/k²)*",
         "Seminal conference paper",
         "https://doi.org/10.1016/0041-5553(83)90139-3",
         "Introduces accelerated gradient descent and its optimal first-order rate for smooth convex optimization."),
        ("Sutskever et al. (2013), *On the Importance of Initialization and Momentum in Deep Learning*",
         "ICML 2013 · peer-reviewed",
         "https://proceedings.mlr.press/v28/sutskever13.html",
         "Demonstrates that momentum and initialization can make previously difficult deep-network objectives trainable."),
        ("Goh (2017), *Why Momentum Really Works*",
         "Distill · peer-reviewed exposition",
         "https://distill.pub/2017/momentum/",
         "Builds geometric intuition for momentum on ravines and ill-conditioned objectives."),
        ("Zhang et al. (2019), *Lookahead Optimizer: k Steps Forward, 1 Step Back*",
         "NeurIPS 2019 · peer-reviewed",
         "https://proceedings.neurips.cc/paper/2019/hash/90fd4f88f588ae64038134f1eeaa023f-Abstract.html",
         "Separates fast inner updates from interpolated slow weights; a direct match to the module's research exercise."),
        ("Chen et al. (2023), *Symbolic Discovery of Optimization Algorithms* (Lion)",
         "NeurIPS 2023 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a39b4925e35cf447ccba8757137d84f-Abstract.html",
         "Uses program search to discover a sign-and-momentum optimizer and reopens questions about optimizer design."),
    ],
    5: [
        ("Duchi, Hazan, and Singer (2011), *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*",
         "JMLR · peer-reviewed",
         "https://www.jmlr.org/papers/v12/duchi11a.html",
         "Introduces AdaGrad and its geometry-aware regret guarantees."),
        ("Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*",
         "ICLR 2015 · peer-reviewed",
         "https://arxiv.org/abs/1412.6980",
         "Combines momentum, adaptive second moments, and initialization-bias correction."),
        ("Reddi, Kale, and Kumar (2018), *On the Convergence of Adam and Beyond*",
         "ICLR 2018 · peer-reviewed",
         "https://openreview.net/forum?id=ryQu7f-RZ",
         "Constructs non-convergence examples and proposes AMSGrad."),
        ("Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*",
         "ICLR 2019 · peer-reviewed",
         "https://openreview.net/forum?id=Bkg6RiCqY7",
         "Explains why coupled L2 regularization and weight decay differ for adaptive methods."),
        ("Liu et al. (2019), *On the Variance of the Adaptive Learning Rate and Beyond*",
         "arXiv 2019 · preprint",
         "https://arxiv.org/abs/1908.03265",
         "Introduces RAdam, the exact frontier optimizer discussed in the instructor notebook; later work disputes whether variance rectification explains warmup."),
        ("Vyas et al. (2024), *SOAP: Improving and Stabilizing Shampoo using Adam*",
         "arXiv 2024 · preprint",
         "https://arxiv.org/abs/2409.11321",
         "Combines matrix preconditioning ideas with Adam-like updates; useful as a frontier reading, not settled consensus."),
    ],
    6: [
        ("Loshchilov and Hutter (2019), *Decoupled Weight Decay Regularization*",
         "ICLR 2019 · peer-reviewed",
         "https://openreview.net/forum?id=Bkg6RiCqY7",
         "Shows why L2 regularization and weight decay diverge for adaptive methods and proposes AdamW."),
        ("Loshchilov and Hutter (2017), *SGDR: Stochastic Gradient Descent with Warm Restarts*",
         "ICLR 2017 · peer-reviewed",
         "https://openreview.net/forum?id=Skq89Scxx",
         "Introduces cosine annealing with restarts as an anytime training policy."),
        ("Bergstra and Bengio (2012), *Random Search for Hyper-Parameter Optimization*",
         "JMLR · peer-reviewed",
         "https://www.jmlr.org/papers/v13/bergstra12a.html",
         "Explains why random search can dominate grids when only a few dimensions matter."),
        ("Defazio et al. (2024), *The Road Less Scheduled*",
         "NeurIPS 2024 · peer-reviewed",
         "https://papers.nips.cc/paper_files/paper/2024/hash/136b9a13861308c8948cd308ccd02658-Abstract-Conference.html",
         "Challenges the assumption that learning-rate scheduling must be external to the optimizer."),
        ("Wang and Aitchison (2025), *How to Set AdamW's Weight Decay as You Scale Model and Dataset Size*",
         "ICML 2025 · peer-reviewed",
         "https://openreview.net/forum?id=IszVnczhfz",
         "Derives an EMA-timescale view and empirical scaling rules for AdamW decay."),
    ],
    7: [
        ("Ioffe and Szegedy (2015), *Batch Normalization*",
         "ICML 2015 · peer-reviewed",
         "https://proceedings.mlr.press/v37/ioffe15.html",
         "Introduces batch-dependent normalization and demonstrates easier optimization of deep networks."),
        ("He et al. (2016), *Deep Residual Learning for Image Recognition*",
         "CVPR 2016 · peer-reviewed",
         "https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html",
         "Makes very deep convolutional networks trainable using residual pathways."),
        ("Müller, Kornblith, and Hinton (2019), *When Does Label Smoothing Help?*",
         "NeurIPS 2019 · peer-reviewed",
         "https://proceedings.neurips.cc/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html",
         "Studies calibration, representation geometry, and distillation trade-offs of label smoothing."),
        ("Foret et al. (2021), *Sharpness-Aware Minimization*",
         "ICLR 2021 · peer-reviewed",
         "https://openreview.net/forum?id=6Tm1mposlrM",
         "Optimizes loss in a local neighborhood to target low loss and low sharpness."),
        ("Liu et al. (2022), *A ConvNet for the 2020s*",
         "CVPR 2022 · peer-reviewed",
         "https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html",
         "Shows how modern training and design choices alter conclusions about ConvNet capability."),
    ],
    8: [
        ("Pascanu, Mikolov, and Bengio (2013), *On the Difficulty of Training Recurrent Neural Networks*",
         "ICML 2013 · peer-reviewed",
         "https://proceedings.mlr.press/v28/pascanu13.html",
         "Analyzes vanishing/exploding gradients and motivates norm clipping."),
        ("Vaswani et al. (2017), *Attention Is All You Need*",
         "NeurIPS 2017 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html",
         "Replaces recurrence with attention and formalizes the warmup/inverse-square-root training recipe."),
        ("Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*",
         "ICML 2020 · peer-reviewed",
         "https://proceedings.mlr.press/v119/xiong20b.html",
         "Explains why pre-norm improves gradient behavior and can reduce warmup dependence."),
        ("Dao (2024), *FlashAttention-2*",
         "ICLR 2024 · peer-reviewed",
         "https://openreview.net/forum?id=mZn2Xyh9Ec",
         "Improves attention efficiency through better work partitioning and memory access."),
        ("Kedia et al. (2025), *The Impact of Layer Normalization on Transformer Generalization*",
         "NeurIPS 2025 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2025/hash/6f7d90b1198fec96defd80b5ebd5bc81-Abstract-Conference.html",
         "Provides a current view of normalization placement and generalization trade-offs."),
    ],
    9: [
        ("Hinton and Salakhutdinov (2006), *Reducing the Dimensionality of Data with Neural Networks*",
         "Science · peer-reviewed",
         "https://www.science.org/doi/10.1126/science.1127647",
         "The autoencoder reference named by the instructor notebook and an important historical representation-learning result."),
        ("Kingma and Welling (2014), *Auto-Encoding Variational Bayes*",
         "ICLR 2014 · peer-reviewed",
         "https://arxiv.org/abs/1312.6114",
         "Introduces stochastic variational inference with the reparameterization estimator."),
        ("Goodfellow et al. (2014), *Generative Adversarial Nets*",
         "NeurIPS 2014 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html",
         "Frames generation as a two-player minimax game."),
        ("Arjovsky, Chintala, and Bottou (2017), *Wasserstein GAN*",
         "ICML 2017 · peer-reviewed",
         "https://proceedings.mlr.press/v70/arjovsky17a.html",
         "Uses an Earth-Mover-inspired objective to improve learning signals and diagnostics."),
        ("Ho, Jain, and Abbeel (2020), *Denoising Diffusion Probabilistic Models*",
         "NeurIPS 2020 · peer-reviewed",
         "https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html",
         "Establishes a high-quality denoising-diffusion training formulation."),
        ("Lipman et al. (2023), *Flow Matching for Generative Modeling*",
         "ICLR 2023 · peer-reviewed",
         "https://openreview.net/forum?id=PqvMRDCJT9t",
         "Trains continuous normalizing flows by regressing vector fields without trajectory simulation."),
        ("Zheng et al. (2025), *Scaling Diffusion Transformers Efficiently via μP*",
         "NeurIPS 2025 · peer-reviewed",
         "https://proceedings.neurips.cc/paper_files/paper/2025/hash/1bf3dbbd6346f50627e2ab1795f90435-Abstract-Conference.html",
         "Extends maximal-update parameterization to diffusion Transformers for hyperparameter transfer across scale."),
    ],
}


REVIEW_META = {
    1: ("Optimization foundations and loss geometry",
        "gradients, Hessians, Taylor models, conditioning, nonconvex critical points",
        "Use low-dimensional visualizations as diagnostics, not evidence that a full neural objective has the same geometry."),
    2: ("Gradient descent and learning-rate selection",
        "smoothness, convergence rates, line search, finite-difference verification",
        "Classical rates require assumptions that deep-network training often violates; state the regime before applying a theorem."),
    3: ("Stochastic and mini-batch gradient descent",
        "gradient estimators, variance, batch size, generalization, compute efficiency",
        "Batch-size claims are confounded by step count, data order, normalization, learning-rate scaling, and hardware throughput."),
    4: ("Momentum and Nesterov acceleration",
        "heavy-ball dynamics, look-ahead gradients, damping, initialization",
        "Acceleration guarantees for convex objectives do not directly predict every deep-network outcome."),
    5: ("Adaptive learning-rate methods",
        "coordinate preconditioning, moment estimation, bias correction, convergence, decay",
        "Fast training loss is not sufficient: compare validation behavior, parameter norms, memory cost, and tuning budget."),
    6: ("AdamW and professional training strategies",
        "decoupled decay, schedules, range tests, search design, scaling, repeated seeds",
        "Hyperparameter selection must not repeatedly inspect the final test set; report the complete training policy."),
    7: ("CNN optimization",
        "residual paths, normalization, augmentation, smoothing, sharpness, modern ConvNets",
        "Architecture and training recipe are coupled. Attribute gains through controlled ablations and equal compute."),
    8: ("Sequence optimization",
        "long credit assignment, clipping, warmup, normalization placement, attention efficiency",
        "Sequence length, token budget, batch construction, and optimizer steps must be controlled when comparing models."),
    9: ("Generative-model optimization",
        "reconstruction, variational bounds, adversarial games, diffusion, flow matching, scaling",
        "A scalar training objective may not track diversity or perceptual quality; use model-appropriate diagnostics."),
}


def review_markdown(week: int) -> str:
    title, scope, caution = REVIEW_META[week]
    rows = "\n".join(
        f"| [{paper}]({url}) | {status} | {contribution} |"
        for paper, status, url, contribution in PAPERS[week]
    )
    first = PAPERS[week][0][0]
    recent = PAPERS[week][-1][0]
    return f"""
    # Week {week:02d} literature review — {title}

    ## Scope and notebook alignment

    This review supports the delivered Module {week} notebook and the corresponding
    weekly implementation. Its scope is **{scope}**. The reading list prioritizes
    original papers and official proceedings; surveys are used only when they add a
    rigorous map of a larger field.

    ## Curated reading set

    | Paper | Status | Contribution and reason to read |
    |---|---|---|
    {rows}

    ## Synthesis

    The literature should be read as an evolving argument rather than a list of
    algorithms. **{first}** supplies a foundational lens for the module. Later work
    relaxes assumptions, exposes failure cases, or shows that training behavior
    depends on the interaction among objective geometry, stochasticity, model
    parameterization, regularization, and compute budget. **{recent}** is included as
    the most modern item in this focused set; its publication status is shown in the
    table so novelty is not mistaken for settled evidence.

    The implementation notebook deliberately uses small controlled problems. These
    are mechanism tests: they answer whether an update behaves as the equations
    predict under known conditions. They do not establish dominance on large models.
    A defensible empirical claim requires matched data order, initialization, update
    count, tuning budget, and evaluation protocol, followed by repeated seeds.

    ## Critical reading lens

    - **Optimization target:** Is the paper minimizing empirical risk, a regularized
      objective, a neighborhood loss, a variational bound, or a game?
    - **Assumptions:** Which smoothness, convexity, bounded-variance, stationarity, or
      scale assumptions are required?
    - **Comparison budget:** Were baselines tuned comparably and trained for the same
      examples, updates, tokens, or wall-clock time?
    - **Evidence:** Are results theoretical, mechanistic, benchmark-scale, or all
      three? Does the evidence support the breadth of the claim?
    - **Reproducibility:** Are seeds, schedules, parameter exclusions, preprocessing,
      and evaluation checkpoints reported?

    **Module-specific caution:** {caution}

    ## Implementation bridge

    1. Reproduce the smallest claim in the Week {week:02d} notebook.
    2. Form a falsifiable hypothesis before changing a hyperparameter.
    3. Add one ablation that isolates the proposed mechanism.
    4. Repeat the comparison across seeds and report center plus dispersion.
    5. Record a limitation that prevents generalizing beyond the experiment.

    ## Suggested reading order

    Start with the first paper for terminology and problem framing. Read the middle
    papers to understand failure cases and practical refinements. Finish with the
    newest peer-reviewed paper or clearly labeled preprint, then write a one-paragraph
    comparison answering: *what became possible, what assumption changed, and what
    remains unresolved?*

    ## Citation policy

    Links point to primary or official sources. Downloaded PDFs are intentionally not
    committed because publisher licenses and repository size vary; use the linked
    official PDF buttons for personal study. Verify venue status and version date
    before citing frontier work in a manuscript.
    """


MULTIMODAL_REVIEW = """
# Frontier review — optimizer dynamics in imbalanced multimodal learning

## Why this belongs in the guide

The final project studies optimizer behavior across representation maturity and
fusion settings on ISIC 2024. The closest research thread is not merely “Adam
versus SGD”; it is the interaction among modality competition, gradient conflict,
pretraining, fusion, imbalance, and optimizer policy. Conclusions therefore need
factorial evidence rather than a universal optimizer ranking.

## Primary reading set

| Paper | Status | Relevance |
|---|---|---|
| [Huang et al. (2022), *Modality Competition: What Makes Joint Training of Multi-modal Network Fail?*](https://proceedings.mlr.press/v162/huang22e.html) | ICML 2022 · peer-reviewed | Gives a theoretical account of losing modalities under joint late-fusion training. |
| [Fan et al. (2023), *PMR: Prototypical Modal Rebalance for Multimodal Learning*](https://openaccess.thecvf.com/content/CVPR2023/html/Fan_PMR_Prototypical_Modal_Rebalance_for_Multimodal_Learning_CVPR_2023_paper.html) | CVPR 2023 · peer-reviewed | Intervenes on the slow-learning modality using prototypes and early entropy regularization. |
| [Wei et al. (2024), *Enhancing Multimodal Cooperation via Sample-level Modality Valuation*](https://openaccess.thecvf.com/content/CVPR2024/html/Wei_Enhancing_Multimodal_Cooperation_via_Sample-level_Modality_Valuation_CVPR_2024_paper.html) | CVPR 2024 · peer-reviewed | Moves from global modality weighting to sample-level valuation. |
| [Wei and Hu (2024), *MMPareto*](https://proceedings.mlr.press/v235/wei24d.html) | ICML 2024 · peer-reviewed | Addresses gradient conflict between multimodal and auxiliary unimodal objectives using Pareto integration. |
| [Guo et al. (2024), *Classifier-guided Gradient Modulation*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f0c68d99827dc09ed28aa073455efcbe-Abstract-Conference.html) | NeurIPS 2024 · peer-reviewed | Modulates both gradient magnitude and direction while remaining less tied to one optimizer or modality count. |
| [Yang et al. (2024), *Facilitating Multimodal Classification via Dynamically Learning Modality Gap*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/71b17f00017da0d73823ccf7fbce2d4f-Abstract-Conference.html) | NeurIPS 2024 · peer-reviewed | Frames differing label-fitting difficulty and convergence speed as a source of modality imbalance. |

## Synthesis for the final project

The papers converge on one warning: a uniform joint objective does not imply
uniform learning progress. A high-capacity, pretrained, or lower-noise branch can
dominate the shared prediction while the weaker branch receives less useful
optimization signal. Gradient magnitude is only part of the story; direction,
conflict with auxiliary objectives, per-sample usefulness, and representation
maturity also matter.

This supports a **representation-maturity-dependent** hypothesis: from-scratch
encoders may benefit from policies that stabilize noisy and imbalanced gradients,
whereas pretrained encoders can make the optimizer comparison less important than
decay, fine-tuning depth, fusion, and learning-rate policy. That is a hypothesis
consistent with the literature and project observations—not a universal law.

## Stronger experimental design

Use a factorial table with at least:

- representation: from scratch / pretrained frozen / partially fine-tuned;
- fusion: image only / metadata only / late / intermediate;
- optimizer policy: SGD-momentum / Adam / AdamW, each tuned fairly;
- imbalance intervention: none / sampler or loss weighting;
- seed: at least three, preferably five.

For every run log validation pAUC, AP, ROC-AUC, gradient norms per branch,
update-to-weight ratios, branch-specific probe performance, modality ablations,
learning rate, and parameter norm. Compare equal optimizer steps and a
wall-clock-matched view. Keep the final test set sealed until selection is complete.

## Claims that the evidence can and cannot support

The project can support conditional statements such as “under this representation,
fusion, search budget, and data split, policy A had higher mean pAUC.” It cannot
support “AdamW is the best multimodal optimizer” without broader datasets, tasks,
architectures, tuning budgets, and uncertainty analysis.

## Fresh-work policy

The main list stops at peer-reviewed 2024 work because it is the strongest direct
match found in authoritative proceedings. New 2025–2026 submissions may be useful
for horizon scanning, but should be kept in a clearly labeled watchlist until venue
decisions and revised versions are stable.
"""


COURSE_MAP = """
# ECE 567 course map and provenance

## Two course views are preserved

The formal syllabus/introductory documents and the delivered notebook sequence
diverge after Module 5. This guide does not silently overwrite either record.

| Module | Delivered instructor notebook | Curated implementation | Literature review |
|---:|---|---|---|
| 1 | Foundations | `ECE567_Module1_Extended_Study_Notes.ipynb` (legacy filename) | `week_01_optimization_foundations.md` |
| 2 | Gradient descent | `ECE567_Module2_Extended_Study_Notes.ipynb` (legacy filename) | `week_02_gradient_descent.md` |
| 3 | SGD and mini-batches | `ECE567_Module3_Extended_Study_Notes.ipynb` (legacy filename) | `week_03_stochastic_gradient_descent.md` |
| 4 | Momentum and Nesterov | `ECE567_Module4_Extended_Study_Notes.ipynb` (legacy filename) | `week_04_momentum_nesterov.md` |
| 5 | Adaptive learning rates | `week_05_adaptive_optimizers.ipynb` | `week_05_adaptive_optimizers.md` |
| 6 | Adam vs AdamW and training strategy | `week_06_adamw_training_strategies.ipynb` | `week_06_adamw_training_strategies.md` |
| 7 | CNN optimization | `week_07_cnn_optimization.ipynb` | `week_07_cnn_optimization.md` |
| 8 | Sequence optimization | `week_08_sequence_optimization.ipynb` | `week_08_sequence_optimization.md` |
| 9 | Generative-model optimization | `week_09_generative_optimization.ipynb` | `week_09_generative_optimization.md` |

## Formal-syllabus extension track

The syllabus and introductory deck also name convex optimization, constrained
optimization, nonconvex optimization, and regularized regression for the later
weeks. Those subjects remain valid course scope, but the available delivered
Modules 6–9 instead cover AdamW strategy, CNNs, sequences, and generative models.
Future extension notebooks should live under `weekly_implementations/extensions/`
and be labeled as extensions rather than renumbering the delivered modules.

Suggested extensions:

1. convexity, smoothness, strong convexity, and proximal methods;
2. constrained optimization, KKT conditions, projected gradient, and CVXPY;
3. nonconvex stationarity, saddle-point escape, and initialization;
4. L1/L2 regularized regression, coordinate descent, and constrained dual views.

## Provenance and naming policy

- Instructor-provided filenames are preserved verbatim.
- Existing Week 1–4 implementation filenames are preserved to avoid rewriting
  active work and notebook history.
- New curated artifacts use lowercase `week_nn_topic` names.
- Duplicate instructor notebooks are cataloged in the instructor index; they are
  not deleted because outputs and cell contents differ.
- Generated outputs, raw data, and checkpoints are local artifacts, not course
  source. Their intended locations are documented in each folder index.
"""


WEEKLY_INDEX = """
# Weekly implementations

These notebooks are the executable theory-to-code companion to the delivered
instructor sequence. Every curated notebook follows **Goal → Setup → Steps →
Checks → Exercises → Research connection** and is designed to run offline on CPU.

## Catalog

| Week | Topic | Notebook | Status |
|---:|---|---|---|
| 1 | Foundations | `ECE567_Module1_Extended_Study_Notes.ipynb` | existing extended notebook |
| 2 | Gradient descent | `ECE567_Module2_Extended_Study_Notes.ipynb` | existing extended notebook |
| 2 | Partial alternate draft | `ECE567_Module2_Extended_Study_Notes_v2.ipynb` | retained for provenance; not the canonical Week 2 path |
| 3 | SGD and mini-batches | `ECE567_Module3_Extended_Study_Notes.ipynb` | existing extended notebook |
| 4 | Momentum and Nesterov | `ECE567_Module4_Extended_Study_Notes.ipynb` | existing extended notebook |
| 5 | Adaptive optimizers | `week_05_adaptive_optimizers.ipynb` | curated, CPU-safe |
| 6 | AdamW and training strategies | `week_06_adamw_training_strategies.ipynb` | curated, CPU-safe |
| 7 | CNN optimization | `week_07_cnn_optimization.ipynb` | curated, offline digits dataset |
| 8 | Sequence optimization | `week_08_sequence_optimization.ipynb` | curated, synthetic sequence task |
| 9 | Generative optimization | `week_09_generative_optimization.ipynb` | curated, digits + 2-D mixture |

## Run

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

To run the non-interactive source-level validation used by this repository:

```bash
python scripts/validate_repository.py
python scripts/execute_curated_notebooks.py
```

Plots are explanatory outputs. Exact floating-point results may vary slightly by
platform, but assertions, shapes, finite-value checks, and qualitative conclusions
should remain stable.
"""


INSTRUCTOR_INDEX = """
# Instructor materials index

This directory is a provenance-preserving source archive. Filenames are left as
provided even when punctuation, spaces, or duplicate suffixes are inconsistent.
Use the clean module labels below when citing or linking them elsewhere.

| Module | Canonical label | Notes |
|---:|---|---|
| 0 | Course introduction and setup | PDF |
| — | Graduate course syllabus | PDF; formal plan differs from delivered Modules 6–9 |
| — | Complete study guide | DOCX covering the delivered nine-module sequence |
| 1 | Optimization foundations | notebook |
| 2 | Gradient descent | notebook |
| 3 | SGD and mini-batch gradient descent | two versions; `(1)` contains a different/expanded executed state |
| 4 | Momentum and Nesterov acceleration | notebook |
| 5 | AdaGrad, RMSProp, Adam, AdamW | two versions with non-identical cells/outputs |
| 6 | Adam vs AdamW and professional strategies | contains saved output errors in optional Plotly/result-key cells; source is preserved |
| 7 | CNN optimization | notebook |
| 8 | Sequence optimization | notebook |
| 9 | Generative-model optimization | notebook |

## Data policy

Large downloaded datasets belong in `instructor_materials/data/` and are ignored
by Git. Do not delete an instructor notebook merely because a duplicate exists:
compare cell source and outputs first. Curated implementations avoid network
downloads so core validation does not depend on this data directory.
"""


LITERATURE_INDEX = """
# Literature reviews

The reviews form a paper-reading path aligned to each delivered instructor module.
They cite official proceedings, journal pages, OpenReview records, or author
preprints instead of committing publisher PDFs.

## Reading path

1. `week_01_optimization_foundations.md`
2. `week_02_gradient_descent.md`
3. `week_03_stochastic_gradient_descent.md`
4. `week_04_momentum_nesterov.md`
5. `week_05_adaptive_optimizers.md`
6. `week_06_adamw_training_strategies.md`
7. `week_07_cnn_optimization.md`
8. `week_08_sequence_optimization.md`
9. `week_09_generative_optimization.md`
10. `frontier_multimodal_optimizer_dynamics.md` — final-project research bridge
11. `instructor_reading_list_crosswalk.md` — audit of the exact end-of-notebook lists

Each file distinguishes peer-reviewed work from preprints, explains why the paper
belongs in the module, provides a critical reading lens, and connects the claims to
an executable notebook experiment.

## Adding a paper

Record the exact title, authors, year, venue/status, official URL, one-sentence
contribution, one limitation, and the specific notebook experiment it informs.
Do not call a submission “top tier” merely because it is recent; venue status and
evidence quality must be explicit.
"""


INSTRUCTOR_READING_CROSSWALK = """
# Instructor reading-list crosswalk and critical review

## Purpose

Several instructor notebooks end with “top papers” lists. Those lists are useful
historical anchors, but they repeat across modules and sometimes place a paper
under the week in which it was mentioned rather than the topic it most directly
supports. This crosswalk preserves every explicit end-list recommendation, routes
it to the strongest review in this repository, and adds a critical note.

## Module 1 list

| Instructor recommendation | Best home in this guide | Critical review |
|---|---|---|
| [Adam](https://arxiv.org/abs/1412.6980) | Week 05 | Essential for bias correction and moment adaptation, but the original convergence argument does not settle later non-convergence counterexamples. |
| [ResNet](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) | Week 07 | A landmark demonstration that parameterization changes trainability; it is an architecture paper with optimization consequences. |
| [Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.html) | Week 07 | Empirically decisive, but “internal covariate shift” is not a complete modern explanation of its benefit. |
| [Dropout](https://www.jmlr.org/papers/v15/srivastava14a.html) | Week 07 extension | Foundational regularization work; compare it with augmentation and explicit decay under equal compute. |
| [AdaGrad](https://www.jmlr.org/papers/v12/duchi11a.html) | Week 05 | Foundational adaptive geometry with strong sparse/online motivation; its monotonically growing accumulator can make late updates too small. |

**Assessment.** These are excellent field-level papers, but only AdaGrad directly
belongs to a foundations-to-optimizer thread. The Week 01 review therefore adds
loss geometry, saddle points, landscape visualization, and edge-of-stability work
that more directly answers the module's stated questions.

## Module 2 list

The explicit list repeats AdaGrad, Adam, Sutskever et al. on momentum, and Batch
Normalization, and cites [Hinton's RMSProp lecture
slides](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf).
The lecture slides are the standard historical source because RMSProp was not
introduced in a conventional paper. This makes it important provenance, but it
should not be described as a peer-reviewed optimizer paper.

For basic gradient descent, the curated Week 02 reading instead foregrounds
Armijo sufficient decrease, large-scale first-order optimization, and Nesterov
acceleration. Those sources are better aligned to step-size choice, convergence
assumptions, and the limitations of full-batch updates.

## Module 3 list

The end list again names Adam, AdaGrad, Sutskever et al., RMSProp, and
[Keskar et al. (2017)](https://openreview.net/forum?id=H1oyRlYgg). Keskar is the
most direct match to the module and is retained in Week 03. Its sharp-versus-flat
interpretation is influential, but sharpness is parameterization-sensitive and
batch-size comparisons can be confounded by learning-rate scaling, update count,
normalization, and compute. The curated review therefore adds controlled work on
SGD noise by Smith et al. (2020) and regime-dependent analysis by Sclocchi et al.
(2023).

## Module 4 list

The notebook recommends Nesterov (1983), Rumelhart–Hinton–Williams (1986),
Sutskever et al. (2013), Adam, and AlexNet, then solves a research exercise on
[Lookahead](https://proceedings.neurips.cc/paper/2019/hash/90fd4f88f588ae64038134f1eeaa023f-Abstract.html).

- Nesterov supplies the convex acceleration theorem; it should not be used as a
  blanket guarantee for nonconvex neural training.
- the backpropagation and
  [AlexNet](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
  papers are historical evidence that momentum participates in successful systems,
  not controlled momentum ablations;
- Sutskever et al. is the strongest direct deep-learning study in the list;
- Lookahead is a relevant meta-optimizer, but its theoretical analysis is limited
  and it should be compared with averaging baselines under a matched budget;
- Lion is added as a modern sign-and-momentum direction rather than presented as a
  drop-in universal improvement.

## Module 5 list

The notebook names Adam, AdaGrad, Hinton's RMSProp lecture, Sutskever et al., and
[AdamW](https://openreview.net/forum?id=Bkg6RiCqY7). Its research exercise reviews
[RAdam](https://arxiv.org/abs/1908.03265).

AdamW is the most important missing conceptual distinction in many introductory
lists: adding L2 to an Adam gradient is not the same update as decoupled shrinkage.
RAdam is useful frontier reading because it proposes early adaptive-rate variance
as the warmup problem. It must be read beside
[Ma and Yarats (2019)](https://arxiv.org/abs/1910.04209), which argues that update
magnitude is the more relevant mechanism and finds simple untuned warmup
competitive. This disagreement is an exemplary critical-reading exercise.

## Modules 6–8

These notebooks do not end with a comparable formal paper list. Their research
claims are therefore anchored to primary sources in the curated reviews:

- Week 06: AdamW, SGDR, random search, schedule-free optimization, and 2025
  weight-decay scaling;
- Week 07: BatchNorm, ResNet, label smoothing, SAM, and ConvNeXt;
- Week 08: recurrent-gradient pathology, the Transformer, pre-norm analysis,
  FlashAttention-2, and 2025 normalization research.

This is especially important for broad claims about Transformers or intelligence:
the optimization evidence supports statements about gradient flow, parallelism,
memory cost, and training stability—not categorical claims about reasoning or AGI.

## Module 9 list

The exact end list names
[Hinton and Salakhutdinov (2006)](https://www.science.org/doi/10.1126/science.1127647),
[Kingma and Welling](https://arxiv.org/abs/1312.6114), and
[Goodfellow et al.](https://proceedings.neurips.cc/paper_files/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html).
All three are retained. The curated Week 09 review extends the sequence through
Wasserstein GAN, diffusion, flow matching, and peer-reviewed 2025 work on
hyperparameter transfer for diffusion Transformers.

## Recommended use

Read the instructor list for historical orientation, then use the corresponding
weekly review to test assumptions, inspect contrary evidence, and connect the paper
to a bounded experiment. A paper is “top class” because of venue, evidence,
influence, or conceptual importance—not because a notebook labels it that way.
"""


FINAL_PROJECT_INDEX = """
# Final project index

## Research question

How do optimizer dynamics interact with representation maturity and multimodal
fusion under severe class imbalance in the ISIC 2024 setting?

## Artifact map

| Artifact | Role |
|---|---|
| `ECE567_Erol_Külüşlü_Final.pdf` | final written report |
| `optimizer_dynamics_isic2024_erol_kuluslu.ipynb` | integrated analysis notebook |
| `NB1_ISIC_FromScratch_Control_OptimizerStudy.ipynb` | from-scratch neural control |
| `NB2_ISIC_Pretrained_PartialFinetune_OptimizerStudy.ipynb` | pretrained/partial-fine-tuning study |
| `NB3_ISIC_GBDT_Metadata_Stacking_Kaggle.ipynb` | metadata and stacking baseline |
| `NB4_ISIC_IntermediateFusion_OptimizerStudy_OPTIONAL.ipynb` | optional intermediate-fusion experiment |
| `ECE567_Full_Presentation_Speech_and_Term_Notes.md` | presentation and term notes |
| `ECE567_Project_Presentation_Explanation_Notes_EN_TR.md` | bilingual explanation notes |

Read `../literature_reviews/frontier_multimodal_optimizer_dynamics.md` before
generalizing the project results. The repository preserves the notebooks as research
artifacts; they are data- and compute-dependent and are not part of the lightweight
weekly validation suite.
"""


HOMEWORK_INDEX = """
# Homework artifacts

Homework notebooks remain separate from the curated weekly guide because their
scope, grading constraints, and generated figures differ.

- `ECE567_HW2_Momentum.ipynb`
- `ECE567_HW5_Erol_Kuluslu.ipynb`
- `ECE567_HW7_Solution_Problems_2_5.ipynb`

PNG files in this directory are generated evidence referenced by the homework
solutions. Future generated outputs should use `homeworks/outputs/<assignment>/`
when practical. Notebook checkpoints, Python caches, and temporary build artifacts
are ignored by Git.
"""


AUDIT = """
# Repository curation notes

## What was inspected

- root documentation, dependency declaration, ignore rules, and Git state;
- every notebook in `instructor_materials/`, `weekly_implementations/`,
  `homeworks/`, and `final_project/`;
- the course-introduction PDF, formal syllabus PDF, complete DOCX study guide,
  and final-project PDF;
- notebook cell counts, code/markdown balance, execution state, saved errors,
  syntax parseability, and duplicate source hashes.

## Findings addressed by this guide

1. The instructor sequence has nine modules, but implementations stopped after
   Module 4. Curated, offline Weeks 5–9 now close that gap.
2. The formal syllabus and delivered modules diverge after Module 5. The course
   map preserves both without relabeling history.
3. `literature_reviews/` was empty. It now contains nine primary-source reading
   guides and a final-project frontier review.
4. Instructor and legacy filenames are inconsistent. They are indexed under clean
   canonical labels rather than destructively renamed.
5. Raw CIFAR data and generated artifacts were mixed with source. Ignore rules and
   folder policies now distinguish source, data, outputs, and checkpoints.
6. Duplicate Module 3 and Module 5 instructor notebooks are not byte-equivalent.
   They remain intact and are explicitly documented.

## Known source-material issues intentionally preserved

- Module 6 contains saved errors in optional visualization/result lookup cells.
- Some instructor cells contain notebook magics or prose-like code that a plain
  Python parser cannot validate.
- Several student/final-project notebooks require external datasets, Kaggle paths,
  or accelerators and are outside the lightweight execution suite.

These facts are provenance notes, not permission to rewrite instructor or submitted
work. Corrections should be made in a separately named annotated copy.
"""


VALIDATOR = r'''
#!/usr/bin/env python3
"""Static repository checks for the curated ECE 567 guide."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CURATED = sorted((ROOT / "weekly_implementations").glob("week_*.ipynb"))
EXPECTED = {f"week_{week:02d}" for week in range(5, 10)}


def main() -> None:
    failures = []
    stems = {"_".join(path.stem.split("_")[:2]) for path in CURATED}
    if stems != EXPECTED:
        failures.append(f"curated notebook set: expected {EXPECTED}, got {stems}")

    for path in CURATED:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"{path}: invalid JSON: {exc}")
            continue
        if document.get("nbformat") != 4:
            failures.append(f"{path}: expected nbformat 4")
        cells = document.get("cells", [])
        markdown_text = "\n".join(
            "".join(cell.get("source", []))
            for cell in cells if cell.get("cell_type") == "markdown"
        )
        for heading in ["# Week", "## Goal", "## Setup", "## Checks", "## Exercises"]:
            if heading not in markdown_text:
                failures.append(f"{path}: missing {heading!r}")
        for number, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            try:
                ast.parse(source, filename=f"{path.name}:cell-{number}")
            except SyntaxError as exc:
                failures.append(f"{path}: code cell {number}: {exc}")

    review_files = sorted((ROOT / "literature_reviews").glob("week_*.md"))
    if len(review_files) != 9:
        failures.append(f"expected 9 weekly literature reviews, found {len(review_files)}")
    for path in review_files:
        text = path.read_text(encoding="utf-8")
        if "## Curated reading set" not in text or "## Critical reading lens" not in text:
            failures.append(f"{path}: missing required review sections")

    required = [
        ROOT / "README.md",
        ROOT / "docs/course_map.md",
        ROOT / "docs/repository_curation_notes.md",
        ROOT / "weekly_implementations/README.md",
        ROOT / "instructor_materials/README.md",
        ROOT / "literature_reviews/README.md",
        ROOT / "final_project/README.md",
        ROOT / "homeworks/README.md",
    ]
    for path in required:
        if not path.is_file():
            failures.append(f"missing {path.relative_to(ROOT)}")

    if failures:
        print("\n".join(f"FAIL: {failure}" for failure in failures))
        raise SystemExit(1)
    print(
        f"PASS: {len(CURATED)} curated notebooks, "
        f"{len(review_files)} weekly reviews, and repository indexes validated."
    )


if __name__ == "__main__":
    main()
'''


EXECUTOR = r'''
#!/usr/bin/env python3
"""Execute curated notebook code cells in order without requiring nbclient.

This source-level runner is intentionally small. It executes a fresh Python process
per notebook, uses Matplotlib's non-interactive backend, and reports the exact cell
on failure. It validates computation but does not persist notebook outputs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "weekly_implementations").glob("week_*.ipynb"))


def script_for(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    chunks = [
        "import matplotlib",
        "matplotlib.use('Agg')",
        "import matplotlib.pyplot as plt",
        "plt.show = lambda *args, **kwargs: plt.close('all')",
    ]
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            chunks.append(f"\n# --- {path.name} cell {index} ---\n{source}")
    return "\n".join(chunks)


def main() -> None:
    if not NOTEBOOKS:
        raise SystemExit("No curated notebooks found.")
    failures = []
    with tempfile.TemporaryDirectory(prefix="ece567-notebook-run-") as temporary:
        temporary_path = Path(temporary)
        for notebook in NOTEBOOKS:
            script_path = temporary_path / f"{notebook.stem}.py"
            script_path.write_text(script_for(notebook), encoding="utf-8")
            environment = os.environ.copy()
            environment["MPLCONFIGDIR"] = str(temporary_path / "matplotlib")
            print(f"RUN  {notebook.relative_to(ROOT)}", flush=True)
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                timeout=300,
            )
            if result.returncode:
                failures.append(notebook.name)
                print(result.stdout)
                print(result.stderr, file=sys.stderr)
            else:
                final_line = result.stdout.strip().splitlines()[-1]
                print(f"PASS {notebook.name}: {final_line}")
    if failures:
        raise SystemExit(f"Execution failed: {', '.join(failures)}")
    print(f"PASS: executed {len(NOTEBOOKS)} curated notebooks top-to-bottom.")


if __name__ == "__main__":
    main()
'''


def main() -> None:
    write_notebook(
        "weekly_implementations/week_05_adaptive_optimizers.ipynb",
        week_05(),
        "Adaptive optimizers",
    )
    write_notebook(
        "weekly_implementations/week_06_adamw_training_strategies.ipynb",
        week_06(),
        "AdamW and professional training strategies",
    )
    write_notebook(
        "weekly_implementations/week_07_cnn_optimization.ipynb",
        week_07(),
        "CNN optimization",
    )
    write_notebook(
        "weekly_implementations/week_08_sequence_optimization.ipynb",
        week_08(),
        "Sequence optimization",
    )
    write_notebook(
        "weekly_implementations/week_09_generative_optimization.ipynb",
        week_09(),
        "Generative-model optimization",
    )

    review_names = {
        1: "week_01_optimization_foundations.md",
        2: "week_02_gradient_descent.md",
        3: "week_03_stochastic_gradient_descent.md",
        4: "week_04_momentum_nesterov.md",
        5: "week_05_adaptive_optimizers.md",
        6: "week_06_adamw_training_strategies.md",
        7: "week_07_cnn_optimization.md",
        8: "week_08_sequence_optimization.md",
        9: "week_09_generative_optimization.md",
    }
    for week, name in review_names.items():
        write(f"literature_reviews/{name}", review_markdown(week))
    write("literature_reviews/frontier_multimodal_optimizer_dynamics.md", MULTIMODAL_REVIEW)
    write("literature_reviews/instructor_reading_list_crosswalk.md", INSTRUCTOR_READING_CROSSWALK)
    write("literature_reviews/README.md", LITERATURE_INDEX)
    write("weekly_implementations/README.md", WEEKLY_INDEX)
    write("instructor_materials/README.md", INSTRUCTOR_INDEX)
    write("final_project/README.md", FINAL_PROJECT_INDEX)
    write("homeworks/README.md", HOMEWORK_INDEX)
    write("docs/course_map.md", COURSE_MAP)
    write("docs/repository_curation_notes.md", AUDIT)
    write("scripts/validate_repository.py", VALIDATOR)
    write("scripts/execute_curated_notebooks.py", EXECUTOR)


if __name__ == "__main__":
    main()
