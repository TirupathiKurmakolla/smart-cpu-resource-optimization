import tensorflow as tf
from tensorflow.keras import layers, models


def build_transformer_lstm(
    input_shape,
    num_heads=2,
    d_model=64,
    lstm_units=64
):
    """
    Build a hybrid Transformer-LSTM model
    for CPU utilization prediction.

    Architecture:
    - Multi-head self-attention (Transformer)
    - Layer normalization
    - LSTM for temporal modeling
    - Dense output layer
    """

    inputs = layers.Input(shape=input_shape)

    # Transformer-style self-attention
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model
    )(inputs, inputs)

    attention_output = layers.LayerNormalization()(
        attention_output
    )

    # LSTM for sequential dependency
    lstm_output = layers.LSTM(
        lstm_units
    )(attention_output)

    outputs = layers.Dense(1)(lstm_output)

    model = models.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


if __name__ == "__main__":
    # Example model build
    model = build_transformer_lstm(
        input_shape=(60, 1)
    )
    model.summary()

