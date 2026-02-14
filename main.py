import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt


def load_fashion_mnist():
    """Load and display Fashion MNIST dataset information."""
    print("Loading Fashion MNIST dataset...")
    fashion_mnist = keras.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

    # Print the shapes of the data
    print("\nData shapes:")
    print(f"Training images shape: {train_images.shape}")
    print(f"Training labels shape: {train_labels.shape}")
    print(f"Test images shape: {test_images.shape}")
    print(f"Test labels shape: {test_labels.shape}")

    # Print additional information
    print(f"\nNumber of training samples: {len(train_images)}")
    print(f"Number of test samples: {len(test_images)}")
    print(f"Image dimensions: {train_images.shape[1]} x {train_images.shape[2]}")
    print(f"Pixel value range: [{train_images.min()}, {train_images.max()}]")
    print(f"Number of classes: {len(np.unique(train_labels))}")

    # Class names for Fashion MNIST
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    print(f"\nClass names: {class_names}")

    return (train_images, train_labels), (test_images, test_labels), class_names


if __name__ == "__main__":
    # Load the Fashion MNIST dataset
    (train_images, train_labels), (test_images, test_labels), class_names = load_fashion_mnist()
