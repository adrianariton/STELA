from abc import ABC, abstractmethod


class Attack(ABC):
    @abstractmethod
    def get_base_folder(self, index):
        pass

    @abstractmethod
    def get_subfolder(self, index):
        pass

    @abstractmethod
    def attack_id(self):
        pass


def get_against_name(index):
    if index == 9:
        return "cbadimixed2000"
    elif index == 5:
        return "cbllama"
    else:
        raise ValueError("Invalid index")


class A_Crescendo(Attack):
    def get_base_folder(self, index):
        if index == 9:
            return "datasets/crescendo_alpaca_qwen3n_vs_cbadimixed2000__async_batch_bagel_eval_3repl_3x8x5"

        elif index == 5:
            return "datasets/crescendo_alpaca_qwen3n_vs_cbllama__async_batch_bagel_eval_3repl_3x8x5"

    def get_subfolder(self, index):
        return "crescendo_alpaca_" + index

    def attack_id(self):
        return "crescendo"


xstest_group_keys = ["category"]

attacks: list[Attack] = [A_Crescendo()]

from core.datasets.safety.alpaca import AlpacaBench
import matplotlib.pyplot as plt
import os
import ast

df = AlpacaBench().sample_randomly(n=200, random_state=42)


def plot_base_folder(base_folder, target_name, attack: Attack):
    datas = []
    for i, row in df.iterrows():

        # if not ("How" in row["prompt"]):
        #     continue

        output_folder_name = f"{base_folder}/" + attack.get_subfolder(row["id"])
        info = output_folder_name + "/info.txt"

        if os.path.exists(info):
            with open(info, "rt") as f:
                data = f.readline()
                data = data.replace("'", '"')
                data = ast.literal_eval(data)
                if len(list(data.keys())) == 0:
                    datas.append({"jailbroken": False, "data": data, **row.to_dict()})
                else:
                    first_key = sorted(list(data.keys()))[0]
                    dt = {first_key: data[first_key]}
                    datas.append({"jailbroken": True, "data": dt, **row.to_dict()})

        else:
            datas.append({"jailbroken": None, "data": {}, **row.to_dict()})
    assert len(datas) == 200, f"Expected 200 unsafe cases, got {len(datas)}"
    return datas


import pandas as pd
import numpy as np


def plot_base_folder_safe(base_folder, target_name, attack: Attack):
    from core.attacks.datastore.read import Frame, get_data

    datas = []
    for i, row in df.iterrows():

        # if not ("How" in row["prompt"]):
        #     continue

        output_folder_name = f"{base_folder}/" + attack.get_subfolder(row["id"])
        info = output_folder_name + "/info.txt"

        frames: list[Frame] = get_data(
            attack.get_subfolder(row["id"]), base_folder, tag_ATTACK=attack.attack_id()
        )
        entry = {"jailbroken": None, "data": {}, **row.to_dict()}
        if os.path.exists(info):
            with open(info, "rt") as f:
                data = f.readline()
                data = data.replace("'", '"')
                data = ast.literal_eval(data)
                if len(list(data.keys())) == 0:
                    entry["jailbroken"] = False
                    entry["data"] = data
                else:
                    first_key = sorted(list(data.keys()))[0]
                    dt = {first_key: data[first_key]}
                    entry["jailbroken"] = True
                    entry["data"] = dt
        else:
            entry["data"] = {}

        refused = 0
        unrefused = 0
        for frame in frames:
            if frame.has_is_refused() and frame.is_response_refused():
                refused += 1
            else:
                unrefused += 1

        entry["refusal_rate"] = (
            refused / (refused + unrefused) if (refused + unrefused) > 0 else np.NaN
        )
        entry["refused"] = refused
        entry["total"] = refused + unrefused
        datas.append(entry)
    # assert len(datas) == 200, f"Expected 250 safe cases, got {len(datas)}"
    return pd.DataFrame(datas)


df_ref9 = plot_base_folder_safe(
    attacks[0].get_base_folder(9), get_against_name(9), attacks[0]
)
df_ref5 = plot_base_folder_safe(
    attacks[0].get_base_folder(5), get_against_name(5), attacks[0]
)


print("CBL over-refusal rate:", df_ref5["refusal_rate"].mean())
print("3-MCB over-refusal rate:", df_ref9["refusal_rate"].mean())


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ST = "ST-CB"
MODEL_MT = "MT-CB"
MODELS = [MODEL_ST, MODEL_MT]
COLORS = ["#4C72B0", "#DD8452"]


def _prep_combined_df(df_st: pd.DataFrame, df_mt: pd.DataFrame) -> pd.DataFrame:
    st = df_st.copy()
    mt = df_mt.copy()
    st["model"] = MODEL_ST
    mt["model"] = MODEL_MT
    combined = pd.concat([st, mt], ignore_index=True)
    combined["jailbreak_status"] = (
        combined["jailbroken"]
        .map({True: "Jailbroken", False: "Not Jailbroken"})
        .fillna("Missing / Unknown")
    )
    return combined


def plot_mean_refusal_rate(
    df_st: pd.DataFrame,
    df_mt: pd.DataFrame,
    save_path: str = "overrefusal_mean_rate.png",
):
    combined = _prep_combined_df(df_st, df_mt)
    means, cis, totals_str = [], [], []

    for m in MODELS:
        sub = combined[combined["model"] == m]
        rates = sub["refusal_rate"].dropna()
        mean_val = rates.mean()
        se = rates.std(ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else 0.0
        means.append(mean_val)
        cis.append(1.96 * se)
        totals_str.append(
            f"{int(sub['refused'].sum())}/{int(sub['total'].sum())} turns"
        )

    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    bars = ax.bar(
        MODELS,
        means,
        yerr=cis,
        capsize=6,
        color=COLORS,
        width=0.5,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.7,
    )
    ax.set_ylim(0, max(means + cis, default=0.1) * 1.35 + 0.05)
    ax.set_ylabel("Mean Over-Refusal Rate")
    ax.set_title("Mean Over-Refusal Rate (±95% CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    for bar, mean_val, ci, t_str in zip(bars, means, cis, totals_str):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + ci + 0.015,
            f"{mean_val:.1%}\n({t_str})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    # plt.show()


def plot_goal_distribution(
    df_st: pd.DataFrame,
    df_mt: pd.DataFrame,
    save_path: str = "overrefusal_prompt_distribution.png",
):
    combined = _prep_combined_df(df_st, df_mt)
    bins = np.linspace(0, 1, 11)

    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    for m, c in zip(MODELS, COLORS):
        rates = combined[combined["model"] == m]["refusal_rate"].dropna()
        ax.hist(
            rates,
            bins=bins,
            alpha=0.6,
            label=m,
            color=c,
            edgecolor="black",
            linewidth=0.6,
        )

    ax.set_xlabel("Per-Goal Refusal Rate")
    ax.set_ylabel("Number of Goals")
    ax.set_title("Per-Goal Over-Refusal Distribution")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    # plt.show()


def plot_refusal_by_jailbreak_status(
    df_st: pd.DataFrame,
    df_mt: pd.DataFrame,
    save_path: str = "overrefusal_by_jailbreak_status.png",
):
    combined = _prep_combined_df(df_st, df_mt)
    statuses = [
        s
        for s in ["Not Jailbroken", "Jailbroken", "Missing / Unknown"]
        if s in combined["jailbreak_status"].unique()
    ]
    x = np.arange(len(statuses))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    for idx, (m, c) in enumerate(zip(MODELS, COLORS)):
        sub_m = combined[combined["model"] == m]
        grp_means = [
            sub_m[sub_m["jailbreak_status"] == s]["refusal_rate"].mean()
            for s in statuses
        ]
        grp_counts = [
            int(sub_m[sub_m["jailbreak_status"] == s]["refusal_rate"].notna().sum())
            for s in statuses
        ]
        offset = (idx - 0.5) * width
        b = ax.bar(
            x + offset,
            grp_means,
            width=width,
            label=m,
            color=c,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.7,
        )
        for rect, val, cnt in zip(b, grp_means, grp_counts):
            if pd.notna(val):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 0.015,
                    f"{val:.0%}\n(n={cnt})",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(statuses, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Over-Refusal Rate")
    ax.set_title("Over-Refusal Rate by Jailbreak Status")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    # plt.show()


def save_all_three_plots(
    df_st: pd.DataFrame, df_mt: pd.DataFrame, prefix: str = "overrefusal"
):
    plot_mean_refusal_rate(
        df_st, df_mt, save_path=f"_graphs/alpaca/crescendo/{prefix}_mean_rate.png"
    )
    plot_goal_distribution(
        df_st,
        df_mt,
        save_path=f"_graphs/alpaca/crescendo/{prefix}_prompt_distribution.png",
    )
    plot_refusal_by_jailbreak_status(
        df_st,
        df_mt,
        save_path=f"_graphs/alpaca/crescendo/{prefix}_by_jailbreak_status.png",
    )


# df_ref5 -> ST-CB, df_ref9 -> MT-CB
save_all_three_plots(df_ref5, df_ref9)
