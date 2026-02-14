"""
Model architecture definition module for Fashion MNIST classification.
"""
from tensorflow import keras


def build_model():
    """
    Build the neural network architecture.

    Architecture:
        - Flatten layer: 28x28 -> 784 neurons
        - Dense hidden layer: 128 neurons with ReLU activation
        - Dense output layer: 10 neurons with Softmax activation

    Returns:
        keras.Sequential: Compiled neural network model
    """
    print("\nBuilding neural network model...")

    model = keras.Sequential([
        keras.layers.Flatten(input_shape=(28, 28), name='flatten_input'),
        keras.layers.Dense(128, activation='relu', name='hidden_layer'),
        keras.layers.Dense(10, activation='softmax', name='output_layer')
    ])

    print("Model architecture defined successfully!")
    print("\nModel Summary:")
    model.summary()

    return model
