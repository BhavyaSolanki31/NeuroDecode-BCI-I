
"""
Om's EEG Classification Model
Based on ShallowConvNet V2B architecture.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model

from .config import (
    INPUT_SHAPE,
    NUM_CLASSES,
    LEARNING_RATE
)


def channel_attention(x, reduction=8):
    """Channel attention mechanism."""

    channels = int(x.shape[-1])

    attention = layers.GlobalAveragePooling2D()(x)
    attention = layers.Dense(
        max(channels // reduction, 1),
        activation="relu"
    )(attention)

    attention = layers.Dense(
        channels,
        activation="sigmoid"
    )(attention)

    attention = layers.Reshape((1, 1, channels))(attention)

    return layers.Multiply()([x, attention])


def build_model():

    inputs = layers.Input(shape=INPUT_SHAPE)

    # Add channel dimension
    x = layers.Reshape(
        (INPUT_SHAPE[0], INPUT_SHAPE[1], 1)
    )(inputs)

    # Multi-scale temporal convolution
    branch_15 = layers.Conv2D(
        24, (1, 15),
        padding="same",
        use_bias=False
    )(x)

    branch_31 = layers.Conv2D(
        24, (1, 31),
        padding="same",
        use_bias=False
    )(x)

    branch_63 = layers.Conv2D(
        24, (1, 63),
        padding="same",
        use_bias=False
    )(x)

    x = layers.Concatenate(axis=-1)([
        branch_15,
        branch_31,
        branch_63
    ])

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    # Spatial depthwise convolution
    x = layers.DepthwiseConv2D(
        kernel_size=(INPUT_SHAPE[0], 1),
        depth_multiplier=2,
        padding="valid",
        use_bias=False,
        depthwise_constraint=tf.keras.constraints.MaxNorm(1.0)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    x = layers.AveragePooling2D(
        pool_size=(1, 4)
    )(x)

    x = layers.Dropout(0.35)(x)

    # Temporal feature refinement
    x = layers.SeparableConv2D(
        96,
        kernel_size=(1, 15),
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)

    # Channel attention
    x = channel_attention(x, reduction=8)

    # Global feature aggregation
    average_features = layers.GlobalAveragePooling2D()(x)
    maximum_features = layers.GlobalMaxPooling2D()(x)

    x = layers.Concatenate()([
        average_features,
        maximum_features
    ])

    # Classification head
    x = layers.Dense(
        96,
        activation="elu",
        kernel_regularizer=tf.keras.regularizers.l2(0.0005)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.50)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ShallowConvNet_V2B_Om"
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
