"""Figures for 14_grpo_reward_functions/THEORY.md.

Run from the repository root:

    uv run python 14_grpo_reward_functions/figures/make_figures.py

numpy and matplotlib only. Every figure illustrates a concept; none is a training result.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, RED, GRAY = "#3B6FB6", "#E07B39", "#4C9F70", "#C8553D", "#8A8F98"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print("wrote", OUT / name)


def group_advantages(rewards, num_generations):
    """GRPO's group standardisation: sample standard deviation (ddof=1), epsilon 1e-6."""
    grouped = np.asarray(rewards, np.float64).reshape(-1, num_generations)
    mean = grouped.mean(axis=1, keepdims=True)
    std = grouped.std(axis=1, ddof=1, keepdims=True)
    return ((grouped - mean) / (std + 1e-6)).reshape(-1)


def baseline_variance():
    """Score-function gradient estimates of a 3-armed bandit, with and without a baseline."""
    rng = np.random.default_rng(0)
    probabilities = np.array([0.5, 0.3, 0.2])
    rewards = np.array([10.0, 11.0, 13.0])
    expected_reward = float(probabilities @ rewards)
    batch, repeats, arm = 16, 4000, 2

    actions = rng.choice(3, size=(repeats, batch), p=probabilities)
    score = (actions == arm).astype(np.float64) - probabilities[arm]     # d log pi(a) / d logit_arm
    sampled_rewards = rewards[actions]
    estimates = {
        "no baseline: weight = r": (score * sampled_rewards).mean(axis=1),
        "baseline: weight = r - E[r]": (score * (sampled_rewards - expected_reward)).mean(axis=1),
    }
    true_gradient = probabilities[arm] * (rewards[arm] - expected_reward)

    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    bins = np.linspace(-2.6, 3.6, 63)
    for (label, values), color in zip(estimates.items(), (ORANGE, BLUE)):
        axis.hist(values, bins=bins, color=color, alpha=0.65,
                  label=f"{label}  (std {values.std():.2f})")
    axis.axvline(true_gradient, color="black", linewidth=1.2, linestyle="--",
                 label=f"exact gradient {true_gradient:.2f}")
    axis.set(xlabel="gradient estimate for the logit of the best arm (mean of 16 samples)",
             ylabel="count over 4,000 batches",
             title="A baseline keeps the mean of the estimate and shrinks its spread")
    axis.legend(fontsize=8.5, loc="upper right")
    save(figure, "baseline_variance.png")


def group_advantage_bars():
    rewards = np.array([3.0, 1.0, 0.5, 0.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    advantages = group_advantages(rewards, 4)
    positions = np.arange(12) + np.repeat([0.0, 0.8, 1.6], 4)
    colors = np.repeat([BLUE, ORANGE, GREEN], 4)

    figure, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
    bars = axes[0].bar(positions, rewards, color=colors, zorder=2)
    for position, reward in zip(positions, rewards):               # values at the foot of the bars, clear of the mean lines
        axes[0].text(position, 0.1, f"{reward:.1f}", ha="center", va="bottom", fontsize=8,
                     color="white" if reward >= 0.5 else "black", zorder=4)
    for start, color in zip((0, 4, 8), (BLUE, ORANGE, GREEN)):
        mean = rewards[start : start + 4].mean()
        axes[0].hlines(mean, positions[start] - 0.45, positions[start + 3] + 0.45, color="black",
                       linestyle="--", linewidth=1, zorder=3)
        axes[0].text(positions[start + 3] + 0.55, mean, f"mean {mean:g}", fontsize=8, va="center")
    axes[0].set(ylabel="reward", ylim=(0, 3.7), xlim=(-0.7, 15.6),
                title="Rewards are standardised inside each group of G = 4 answers")

    bars = axes[1].bar(positions, advantages, color=colors)
    axes[1].bar_label(bars, fmt="%+.2f", fontsize=8, padding=2)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set(ylabel="advantage", ylim=(-2.0, 2.0))
    axes[1].set_xticks([positions[0:4].mean(), positions[4:8].mean(), positions[8:12].mean()],
                       ["prompt A\none clear winner", "prompt B\none clear loser", "prompt C\nall equal: no gradient"])
    figure.tight_layout()
    save(figure, "group_advantages.png")


def zero_gradient_groups():
    success = np.linspace(0.0, 1.0, 401)
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    for generations, color in zip((2, 4, 8, 16), (GRAY, BLUE, GREEN, ORANGE)):
        dead = success**generations + (1 - success) ** generations
        axis.plot(success, dead, color=color, label=f"G = {generations}")
        axis.plot(0.05, 0.05**generations + 0.95**generations, "o", color=color, markersize=5)
    axis.axvline(0.05, color="black", linewidth=0.8, linestyle=":")
    axis.text(0.06, 0.03, "p = 0.05", fontsize=8.5)
    axis.set(xlabel="p: probability that one sampled answer earns the reward",
             ylabel="share of groups with all rewards equal",
             title="A 0/1 reward gives no gradient when the whole group agrees",
             ylim=(0, 1.02), xlim=(0, 1))
    axis.legend(title="group size", fontsize=9)
    save(figure, "zero_gradient_groups.png")


def clipped_objective():
    ratio = np.linspace(0.4, 1.6, 601)
    epsilon = 0.2
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for axis, advantage, color, flat in zip(axes, (1.0, -1.0), (GREEN, RED), ((1 + epsilon, 1.6), (0.4, 1 - epsilon))):
        unclipped = ratio * advantage
        clipped = np.clip(ratio, 1 - epsilon, 1 + epsilon) * advantage
        axis.plot(ratio, unclipped, color=GRAY, linestyle="--", label=r"unclipped: $\rho A$")
        axis.plot(ratio, np.minimum(unclipped, clipped), color=color, linewidth=2.2,
                  label=r"$\min(\rho A,\ \mathrm{clip}(\rho)\,A)$")
        axis.axvspan(*flat, color=GRAY, alpha=0.18, label="flat: zero gradient")
        axis.axvline(1.0, color="black", linewidth=0.8, linestyle=":")
        axis.set(xlabel=r"probability ratio $\rho$ = new / old",
                 title=f"advantage A = {advantage:+.0f}", xlim=(0.4, 1.6))
        axis.legend(fontsize=8.5, loc="upper left" if advantage > 0 else "lower left")
    axes[0].set_ylabel("objective (to maximise)")
    figure.suptitle(r"PPO's clipped objective, $\epsilon$ = 0.2", y=1.02)
    save(figure, "clipped_objective.png")


def kl_penalty():
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))

    actor = np.linspace(0.005, 0.995, 400)
    for reference, color in ((0.5, BLUE), (0.9, ORANGE)):
        divergence = actor * np.log(actor / reference) + (1 - actor) * np.log((1 - actor) / (1 - reference))
        axes[0].plot(actor, divergence, color=color, label=f"reference gives the token p = {reference}")
        axes[0].plot(reference, 0, "o", color=color, markersize=5)
    axes[0].set(xlabel="probability the actor gives the same token",
                ylabel=r"KL(actor $\parallel$ reference), nats", ylim=(0, 2.0),
                title="KL between two next-token distributions (2 tokens)")
    axes[0].legend(fontsize=8.5, loc="upper right")

    log_ratio = np.linspace(-2.0, 2.0, 400)                      # log(pi_ref / pi_theta) of the sampled token
    estimator = np.exp(log_ratio) - log_ratio - 1
    axes[1].plot(log_ratio, estimator, color=GREEN, linewidth=2, label=r"$x - \log x - 1$, with $x = \pi_{ref}/\pi_\theta$")
    axes[1].plot(log_ratio, 0.5 * log_ratio**2, color=GRAY, linestyle="--", label=r"$\frac{1}{2}(\log x)^2$ (small-step approximation)")
    axes[1].set(xlabel=r"$\log x = \log \pi_{ref}(o_t) - \log \pi_\theta(o_t)$ for a sampled token",
                ylabel="per-token penalty", ylim=(0, 3.2),
                title="The per-token KL estimator of the GRPO paper")
    axes[1].legend(fontsize=8.5, loc="upper center")
    figure.tight_layout()
    save(figure, "kl_penalty.png")


if __name__ == "__main__":
    baseline_variance()
    group_advantage_bars()
    zero_gradient_groups()
    clipped_objective()
    kl_penalty()
