
import pandas as pd
import numpy as np

def generate_dataset(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    weapon_types = ['sword','axe','bow','staff','dagger','mace']
    wt = rng.choice(weapon_types, size=n, p=[0.25,0.15,0.2,0.15,0.15,0.1])
    df = pd.DataFrame({
        'player_level': rng.integers(1, 101, size=n),
        'avg_damage': rng.normal(150, 60, size=n).clip(5, 1000),
        'dungeon_time_min': rng.uniform(5, 240, size=n),
        'luck': rng.uniform(0, 1, size=n),
        'weapon_type': wt
    })
    weapon_modifier = {'sword':1.0,'axe':1.05,'bow':0.95,'staff':1.1,'dagger':0.9,'mace':1.02}
    wm = df['weapon_type'].map(weapon_modifier)
    base_score = (0.2*df['player_level'] + 0.12*(df['avg_damage']/100) + 0.08*(df['dungeon_time_min']/10) + 45.0*df['luck'] + 5.0*np.log1p(df['player_level'])*df['luck']) * wm
    noise = np.random.default_rng(seed+1).normal(0,6.0,size=n)
    df['drop_chance_pct'] = np.clip(base_score + noise, 0, 100)
    return df

if __name__ == '__main__':
    df = generate_dataset(5000)
    df.to_csv('dataset_synthetic.csv', index=False)
    print('dataset_synthetic.csv generated')
