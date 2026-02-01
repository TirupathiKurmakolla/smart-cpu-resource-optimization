import numpy as np
import pandas as pd

def generate_cpu_utilization(
    minutes=1440 * 30,
    noise_std=0.05
):
    """
    Generate synthetic CPU utilization data.

    Based on the project report:
    - Daily sinusoidal pattern
    - Gaussian noise
    - Values clipped between 0 and 1
    """

    time = np.arange(minutes)

    # Daily usage pattern (sine wave)
    base_pattern = 0.5 + 0.3 * np.sin(2 * np.pi * time / 1440)

    # Random noise
    noise = np.random.normal(0, noise_std, minutes)

    cpu_utilization = np.clip(base_pattern + noise, 0, 1)

    df = pd.DataFrame({
        "timestamp": time,
        "cpu_utilization": cpu_utilization
    })

    return df


if __name__ == "__main__":
    df = generate_cpu_utilization()
    df.to_csv("cpu_utilization.csv", index=False)
    print("Synthetic CPU data generated.")

