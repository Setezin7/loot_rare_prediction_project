"""
Synthetic Dataset Generator for Loot Rare Prediction

This module generates a synthetic dataset with game attributes
and corresponding drop chance percentages for model training.
"""

import pandas as pd
import numpy as np


DEFAULT_SAMPLES = 5000
DEFAULT_SEED = 42
WEAPON_TYPES = ['sword', 'axe', 'bow', 'staff', 'dagger', 'mace']
WEAPON_PROBABILITIES = [0.25, 0.15, 0.20, 0.15, 0.15, 0.10]


WEAPON_MODIFIERS = {
    'sword': 1.00,
    'axe': 1.05,
    'bow': 0.95,
    'staff': 1.10,
    'dagger': 0.90,
    'mace': 1.02
}


PLAYER_LEVEL_MIN = 1
PLAYER_LEVEL_MAX = 100
AVG_DAMAGE_MEAN = 150
AVG_DAMAGE_STD = 60
AVG_DAMAGE_MIN = 5
AVG_DAMAGE_MAX = 1000
DUNGEON_TIME_MIN = 5
DUNGEON_TIME_MAX = 240
LUCK_MIN = 0.0
LUCK_MAX = 1.0

#
COEFF_LEVEL = 0.20
COEFF_DAMAGE = 0.12
COEFF_TIME = 0.08
COEFF_LUCK = 45.0
COEFF_LOG_LEVEL = 5.0
BASE_DROP_CHANCE = 5.0
NOISE_MEAN = 0.0
NOISE_STD = 6.0
DROP_CHANCE_MIN = 0.0
DROP_CHANCE_MAX = 100.0


def generate_dataset(num_samples=DEFAULT_SAMPLES, seed=DEFAULT_SEED):
    """
    Generate synthetic dataset with game attributes and drop chances.

    Args:
        num_samples (int): Number of samples to generate
        seed (int): Random seed for reproducibility

    Returns:
        pd.DataFrame: Generated dataset with features and target
    """
    rng = np.random.default_rng(seed)

   
    weapon_types = rng.choice(
        WEAPON_TYPES,
        size=num_samples,
        p=WEAPON_PROBABILITIES
    )

    # Create base DataFrame with features
    df = pd.DataFrame({
        'player_level': rng.integers(
            PLAYER_LEVEL_MIN,
            PLAYER_LEVEL_MAX + 1,
            size=num_samples
        ),
        'avg_damage': rng.normal(
            AVG_DAMAGE_MEAN,
            AVG_DAMAGE_STD,
            size=num_samples
        ).clip(AVG_DAMAGE_MIN, AVG_DAMAGE_MAX),
        'dungeon_time_min': rng.uniform(
            DUNGEON_TIME_MIN,
            DUNGEON_TIME_MAX,
            size=num_samples
        ),
        'luck': rng.uniform(
            LUCK_MIN,
            LUCK_MAX,
            size=num_samples
        ),
        'weapon_type': weapon_types
    })

    # Apply weapon-specific modifiers
    weapon_modifier = df['weapon_type'].map(WEAPON_MODIFIERS)

    # Calculate drop chance based on formula
    base_score = (
        COEFF_LEVEL * df['player_level'] +
        COEFF_DAMAGE * (df['avg_damage'] / 100) +
        COEFF_TIME * (df['dungeon_time_min'] / 10) +
        COEFF_LUCK * df['luck'] +
        COEFF_LOG_LEVEL * np.log1p(df['player_level']) * df['luck'] +
        BASE_DROP_CHANCE
    ) * weapon_modifier

    # Add noise for realism
    noise = np.random.default_rng(seed + 1).normal(
        NOISE_MEAN,
        NOISE_STD,
        size=num_samples
    )

    # Final drop chance with bounds
    df['drop_chance_pct'] = np.clip(
        base_score + noise,
        DROP_CHANCE_MIN,
        DROP_CHANCE_MAX
    )

    return df


def main():
    """Main function to generate and save dataset."""
    print('Generating synthetic dataset...')
    dataset = generate_dataset(DEFAULT_SAMPLES, DEFAULT_SEED)

    output_path = '../models/dataset_synthetic.csv'
    dataset.to_csv(output_path, index=False)

    print(f'Successfully generated {len(dataset)} samples')
    print(f'Dataset saved to: {output_path}')
    print(f'Shape: {dataset.shape}')


if __name__ == '__main__':
    main()
