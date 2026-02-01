import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_cpu_data(csv_path):
    """
    Load CPU utilization CSV file.
    """
    df = pd.read_csv(csv_path)
    return df


def normalize_cpu_data(df):
    """
    Normalize CPU utilization between 0 and 1
    using MinMax scaling.
    """
    scaler = MinMaxScaler()
    df["cpu_utilization"] = scaler.fit_transform(
        df[["cpu_utilization"]]
    )
    return df, scaler


def create_sequences(data, window_size=60):
    """
    Create sliding window sequences for time-series models.
    """
    sequences = []
    targets = []

    for i in range(len(data) - window_size):
        sequences.append(data[i:i + window_size])
        targets.append(data[i + window_size])

    return np.array(sequences), np.array(targets)


if __name__ == "__main__":
    df = load_cpu_data("cpu_utilization.csv")
    df, scaler = normalize_cpu_data(df)

    cpu_values = df["cpu_utilization"].values
    X, y = create_sequences(cpu_values)

    print(f"Sequences shape: {X.shape}")
    print(f"Targets shape: {y.shape}")

