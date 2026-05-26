"""
Feature Engineering for Poker Hand Prediction.
Strong poker-specific domain knowledge features.
"""
import numpy as np
import pandas as pd


def engineer_features(df):
    """
    Create powerful poker-specific features from raw cards.
    df: DataFrame with columns S1,C1,S2,C2,S3,C3,S4,C4,S5,C5
    """
    df = df.copy()

    suits = df[["S1", "S2", "S3", "S4", "S5"]].values
    ranks = df[["C1", "C2", "C3", "C4", "C5"]].values

    # --- Suits features ---
    df["unique_suits"] = np.apply_along_axis(lambda row: len(set(row)), 1, suits)
    df["max_suit_count"] = np.apply_along_axis(
        lambda row: max(np.bincount(row, minlength=5)), 1, suits
    )
    df["is_flush"] = (df["unique_suits"] == 1).astype(int)

    # --- Rank features ---
    df["unique_ranks"] = np.apply_along_axis(lambda row: len(set(row)), 1, ranks)
    df["max_rank_count"] = np.apply_along_axis(
        lambda row: max(np.bincount(row, minlength=14)), 1, ranks
    )
    df["min_rank"] = ranks.min(axis=1)
    df["max_rank"] = ranks.max(axis=1)
    df["rank_range"] = df["max_rank"] - df["min_rank"]

    # Rank sorted
    ranks_sorted = np.sort(ranks, axis=1)

    # Check Straight: ranks are consecutive
    def check_straight(r):
        r_sorted = sorted(set(r))
        if len(r_sorted) != 5:
            return 0
        if r_sorted[-1] - r_sorted[0] == 4:
            return 1
        # Ace-low straight: A-2-3-4-5
        if r_sorted == [1, 2, 3, 4, 13]:
            return 1
        return 0

    df["is_straight"] = np.apply_along_axis(check_straight, 1, ranks)

    # --- Count-based features ---
    # Count of each rank occurrence
    def rank_counts(r):
        from collections import Counter
        c = Counter(r)
        vals = sorted(c.values(), reverse=True)
        while len(vals) < 5:
            vals.append(0)
        return vals[:5]

    rc = np.apply_along_axis(rank_counts, 1, ranks)
    df["rank_count_1"] = rc[:, 0]   # highest count (e.g., 4 of kind = 4)
    df["rank_count_2"] = rc[:, 1]   # second highest
    df["rank_count_3"] = rc[:, 2]
    df["rank_count_4"] = rc[:, 3]
    df["rank_count_5"] = rc[:, 4]

    # --- Pair/Triple/Quad detection ---
    df["has_pair"] = (df["rank_count_1"] >= 2).astype(int)
    df["has_three"] = (df["rank_count_1"] >= 3).astype(int)
    df["has_four"] = (df["rank_count_1"] >= 4).astype(int)
    df["has_two_pairs"] = (df["rank_count_1"] == 2) & (df["rank_count_2"] == 2)
    df["has_full_house"] = (df["rank_count_1"] == 3) & (df["rank_count_2"] == 2)

    # --- Hand strength composite ---
    df["hand_strength_score"] = (
        df["has_four"] * 7 +
        df["has_full_house"] * 6 +
        df["is_flush"] * 5 +
        df["is_straight"] * 4 +
        df["has_three"] * 3 +
        df["has_two_pairs"] * 2 +
        df["has_pair"] * 1
    )

    # --- Straight Flush & Royal Flush ---
    df["is_straight_flush"] = (df["is_straight"] == 1) & (df["is_flush"] == 1)
    df["is_royal_flush"] = (
        (ranks_sorted[:, -1] == 13) &
        (ranks_sorted[:, 0] == 1) &
        (df["is_straight"] == 1) &
        (df["is_flush"] == 1)
    ).astype(int)
    df["is_straight_flush"] = df["is_straight_flush"].astype(int)

    # --- Rank diffs (gap features) ---
    df["rank_gap_1"] = ranks_sorted[:, 1] - ranks_sorted[:, 0]
    df["rank_gap_2"] = ranks_sorted[:, 2] - ranks_sorted[:, 1]
    df["rank_gap_3"] = ranks_sorted[:, 3] - ranks_sorted[:, 2]
    df["rank_gap_4"] = ranks_sorted[:, 4] - ranks_sorted[:, 3]
    df["rank_sum_gaps"] = df["rank_gap_1"] + df["rank_gap_2"] + df["rank_gap_3"] + df["rank_gap_4"]

    # --- Sorted rank values (as features) ---
    for i in range(5):
        df[f"rank_sorted_{i}"] = ranks_sorted[:, i]

    # --- Suits counts as separate features ---
    for suit in range(1, 5):
        df[f"suit_{suit}_count"] = np.sum(suits == suit, axis=1)

    # --- Distinct rank differences ---
    df["distinct_rank_pairs"] = df["unique_ranks"] * (df["unique_ranks"] - 1) // 2

    # --- Sum and mean of ranks ---
    df["rank_sum"] = ranks.sum(axis=1)
    df["rank_mean"] = ranks.mean(axis=1)
    df["rank_std"] = ranks.std(axis=1)
    df["rank_std"] = df["rank_std"].fillna(0)

    # --- Product of ranks ---
    df["rank_product"] = np.log1p(ranks.prod(axis=1))

    # --- Is mono-rank (all same) ---
    df["is_mono_rank"] = (df["unique_ranks"] == 1).astype(int)

    # --- Is sequential (consecutive ranks) ---
    df["is_sequential"] = df["is_straight"]

    # --- Kickers ---
    # Second highest card (2nd kicker)
    df["second_highest_rank"] = ranks_sorted[:, 3]
    df["third_highest_rank"] = ranks_sorted[:, 2]
    df["fourth_highest_rank"] = ranks_sorted[:, 1]
    df["lowest_rank"] = ranks_sorted[:, 0]

    # --- Interaction: suit+rank combo ---
    for i in range(5):
        df[f"sr_{i+1}"] = suits[:, i] * 100 + ranks[:, i]

    return df
