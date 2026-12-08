"""Figures for 15_agentic_rl_custom_environment/THEORY.md.

Run from the repository root:

    uv run python 15_agentic_rl_custom_environment/figures/make_figures.py

numpy and matplotlib only. The game rules below repeat the reward table of the notebook, so
the returns of the scripted players are arithmetic, not training results. Token counts in the
budget figure are illustrative round numbers, not measurements.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, RED, GRAY = "#3B6FB6", "#E07B39", "#4C9F70", "#C8553D", "#8A8F98"
LIGHT = "#D9DCE1"

LOW, HIGH, MAX_TURNS = 1, 20, 6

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


def play(policy, secret):
    """The guessing game of the notebook. `policy(history)` gets [(guess, hint), ...] and returns a guess or None.

    Rewards: correct 1.0 + 0.1 per unused turn; guess already ruled out -0.1; unreadable -0.2; else 0."""
    low_bound, high_bound = LOW, HIGH
    history, rewards = [], []
    for turn in range(1, MAX_TURNS + 1):
        guess = policy(history)
        if guess is None:
            rewards.append(-0.2)
            history.append((None, "malformed"))
        elif guess == secret:
            rewards.append(1.0 + 0.1 * (MAX_TURNS - turn))
            break
        else:
            ruled_out = not (low_bound <= guess <= high_bound)
            if guess < secret:
                low_bound = max(low_bound, guess + 1)
                history.append((guess, "higher"))
            else:
                high_bound = min(high_bound, guess - 1)
                history.append((guess, "lower"))
            rewards.append(-0.1 if ruled_out else 0.0)
    return rewards


def binary_search(history):
    low, high = LOW, HIGH
    for guess, hint in history:
        if hint == "higher":
            low = guess + 1
        elif hint == "lower":
            high = guess - 1
    return (low + high) // 2


def counting(history):
    return len(history) + 1


def one_step_from_15(history):
    return 15 + sum(hint == "higher" for _, hint in history) - sum(hint == "lower" for _, hint in history)


def scripted(replies):
    return lambda history: replies[len(history)]


def reward_to_go(rewards):
    return np.cumsum(np.asarray(rewards)[::-1])[::-1]


def episode_returns():
    episodes = [
        ("Binary search, secret 13\nguesses 10, 15, 12, 13", play(binary_search, 13)),
        ("A sloppy episode, secret 13\n10, unreadable, 8 (ruled out), 15, 12, 13",
         play(scripted([10, None, 8, 15, 12, 13]), 13)),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), sharey=True)
    for axis, (title, rewards) in zip(axes, episodes):
        turns = np.arange(1, len(rewards) + 1)
        colors = [GREEN if reward > 0 else RED if reward < 0 else GRAY for reward in rewards]
        bars = axis.bar(turns, rewards, color=colors, width=0.55, label="step reward $r_t$")
        axis.bar_label(bars, fmt="%+.1f", fontsize=8, padding=6)
        axis.plot(turns, reward_to_go(rewards), color=BLUE, marker="o", label="reward-to-go $G_t$ (mc_return)")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set(xlabel="turn", xticks=np.arange(1, MAX_TURNS + 1), xlim=(0.4, MAX_TURNS + 0.6), ylim=(-0.45, 1.55),
                 title=f"{title}\nepisode return {sum(rewards):+.1f}")
    axes[0].set_ylabel("reward")
    axes[0].legend(fontsize=8.5, loc="lower right")
    figure.tight_layout()
    save(figure, "episode_returns.png")


def scripted_players():
    secrets = np.arange(LOW, HIGH + 1)
    players = (("binary search", binary_search, GREEN, "o"),
               ("one step at a time from 15", one_step_from_15, ORANGE, "s"),
               ("counting 1, 2, 3, ...", counting, BLUE, "^"))

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for name, policy, color, marker in players:
        returns = np.array([sum(play(policy, int(secret))) for secret in secrets])
        axes[0].plot(secrets, returns, color=color, marker=marker, markersize=4.5, linewidth=1.2,
                     label=f"{name} (mean {returns.mean():.2f})")
    axes[0].axhline(-0.2 * MAX_TURNS, color=RED, linestyle="--", linewidth=1,
                    label=f"never a readable guess ({-0.2 * MAX_TURNS:.1f})")
    axes[0].set(xlabel="secret number", ylabel="episode return", xticks=secrets[::1], ylim=(-1.4, 2.6),
                title="Return of three scripted players for every secret")
    axes[0].tick_params(axis="x", labelsize=7.5)
    axes[0].legend(fontsize=8, loc="upper left", ncols=2)

    turns = np.arange(0, MAX_TURNS + 1)
    halving = [HIGH]
    for _ in range(MAX_TURNS):
        halving.append(halving[-1] // 2)                           # worst case after a wrong middle guess
    linear = [max(HIGH - turn, 0) for turn in turns]
    axes[1].step(turns, halving, where="mid", color=GREEN, marker="o", label="guess the middle: n -> floor(n / 2)")
    axes[1].step(turns, linear, where="mid", color=BLUE, marker="^", label="guess one end: n -> n - 1")
    axes[1].set(xlabel="wrong guesses made so far", ylabel="candidates still possible (worst case)",
                xticks=turns, yticks=np.arange(0, 21, 5), ylim=(-0.8, 21), title="Why binary search fits in the 6 turns")
    axes[1].legend(fontsize=8.5, loc="center right")
    figure.tight_layout()
    save(figure, "scripted_players.png")


def token_budget():
    """Illustrative accounting of the episode budget. The numbers are round examples, not measurements."""
    env_tokens, allowance = 24, 16
    budget = MAX_TURNS * (allowance + env_tokens)                 # the sizing rule of the notebook: 240
    episodes = {
        "short turns\n(7 tokens each)": [("model", 7), ("env", env_tokens)] * (MAX_TURNS - 1) + [("model", 7)],
        "rambling turns\n(50 tokens each)": [("model", 50), ("env", env_tokens)] * 3 + [("model", budget - 3 * 74)],
    }
    colors = {"model": GREEN, "env": BLUE}

    figure, axis = plt.subplots(figsize=(10.5, 2.9))
    for row, (label, segments) in enumerate(episodes.items()):
        position = 0
        for kind, length in segments:
            axis.barh(row, length, left=position, color=colors[kind], edgecolor="white", height=0.55)
            if length >= 7:
                axis.text(position + length / 2, row, str(length), ha="center", va="center", fontsize=7.5, color="white")
            position += length
    axis.axvline(budget, color=RED, linewidth=1.6)
    axis.text(budget + 3, 0.5, f"budget\n{budget} tokens", color=RED, fontsize=9, va="center")
    axis.annotate("budget used up inside turn 4:\nthe episode ends, the action is never scored",
                  xy=(budget - 9, 1.3), xytext=(150, 1.72), fontsize=8.5, ha="center",
                  arrowprops={"arrowstyle": "->", "color": "black", "linewidth": 0.8})
    axis.annotate("6 turns fit with room to spare", xy=(181, 0.0), xytext=(205, -0.62), fontsize=8.5,
                  ha="center", arrowprops={"arrowstyle": "->", "color": "black", "linewidth": 0.8})
    axis.set(yticks=[0, 1], yticklabels=list(episodes), xlabel="tokens after the prompt (illustrative numbers)",
             xlim=(0, budget + 40), ylim=(-0.9, 2.0),
             title="One budget for the whole episode: model turns and environment replies both count")
    axis.legend(handles=[Patch(color=GREEN, label="sampled by the model (trained on)"),
                         Patch(color=BLUE, label="environment reply + chat template (context)")],
                fontsize=8.5, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    save(figure, "token_budget.png")


def episode_advantages():
    """A group of G = 4 episodes for one task: one advantage per episode, applied to its sampled tokens only."""
    episodes = [
        ("win on turn 3", play(scripted([10, 15, 13]), 13)),
        ("win on turn 6", play(scripted([3, 6, 9, 11, 12, 13]), 13)),
        ("no win, all guesses useful", play(scripted([1, 2, 3, 4, 5, 6]), 13)),
        ("no win, 1 unreadable, 1 ruled out", play(scripted([10, None, 8, 11, 12, 14]), 13)),
    ]
    returns = np.array([sum(rewards) for _, rewards in episodes])
    advantages = (returns - returns.mean()) / (returns.std(ddof=1) + 1e-6)
    limit = np.abs(advantages).max()
    colormap = plt.get_cmap("RdBu")
    model_tokens, env_tokens = 7, 12                               # drawn widths only

    figure, axis = plt.subplots(figsize=(10.6, 3.5))
    for row, ((label, rewards), episode_return, advantage) in enumerate(zip(episodes, returns, advantages)):
        y = len(episodes) - 1 - row
        color = colormap(0.5 + 0.42 * advantage / limit)
        position = 0
        for turn in range(len(rewards)):
            axis.barh(y, model_tokens, left=position, color=color, edgecolor="white", height=0.62)
            position += model_tokens
            if turn < len(rewards) - 1:
                axis.barh(y, env_tokens, left=position, color=LIGHT, edgecolor="white", height=0.62, hatch="///")
                position += env_tokens
        axis.text(-2, y, label, ha="right", va="center", fontsize=8.5)
        axis.text(116, y, f"return {episode_return:+.1f}   advantage {advantage:+.2f}", va="center", fontsize=8.5)
    axis.set(xlim=(-48, 160), ylim=(-0.6, len(episodes) - 0.3), xticks=[], yticks=[],
             title="One task, G = 4 episodes: each sampled token carries the advantage of its episode")
    for side in ("left", "bottom"):
        axis.spines[side].set_visible(False)
    axis.legend(handles=[Patch(color=colormap(0.9), label="model turn, positive advantage: made more likely"),
                         Patch(color=colormap(0.1), label="model turn, negative advantage: made less likely"),
                         Patch(facecolor=LIGHT, hatch="///", edgecolor="white", label="environment reply: masked out of the loss")],
                fontsize=8.5, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(figure, "episode_advantages.png")


if __name__ == "__main__":
    episode_returns()
    scripted_players()
    token_budget()
    episode_advantages()
    for name, policy in (("binary search", binary_search), ("counting", counting), ("one step from 15", one_step_from_15)):
        returns = [sum(play(policy, secret)) for secret in range(LOW, HIGH + 1)]
        turns = [len(play(policy, secret)) for secret in range(LOW, HIGH + 1)]
        print(f"{name:18s} mean return {np.mean(returns):.3f} | max turns {max(turns)}")
