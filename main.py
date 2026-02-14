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
    print(f"Pixel value range (before normalization): [{train_images.min()}, {train_images.max()}]")
    print(f"Number of classes: {len(np.unique(train_labels))}")

    # Normalize pixel values to be in the range [0, 1]
    print("\nNormalizing pixel values to [0, 1] range...")
    train_images = train_images / 255.0
    test_images = test_images / 255.0
    print(f"Pixel value range (after normalization): [{train_images.min()}, {train_images.max()}]")

    # Apply one-hot encoding to labels
    print("\nApplying one-hot encoding to labels...")
    print(f"Labels shape (before one-hot encoding): {train_labels.shape}")
    print(f"Example label before encoding: {train_labels[0]}")

    train_labels = keras.utils.to_categorical(train_labels, 10)
    test_labels = keras.utils.to_categorical(test_labels, 10)

    print(f"Labels shape (after one-hot encoding): {train_labels.shape}")
    print(f"Example label after encoding: {train_labels[0]}")

    # Class names for Fashion MNIST
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    print(f"\nClass names: {class_names}")

    return (train_images, train_labels), (test_images, test_labels), class_names


def build_model():
    """Build the neural network architecture."""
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


def compile_and_train(model, train_images, train_labels, test_images, test_labels, epochs=10):
    """Compile and train the model."""
    print("\nCompiling the model...")

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("Model compiled successfully!")
    print("\nStarting training...")

    history = model.fit(
        train_images,
        train_labels,
        epochs=epochs,
        batch_size=32,
        validation_data=(test_images, test_labels),
        verbose=1
    )

    print("\nTraining completed!")

    return history


if __name__ == "__main__":
    # Load the Fashion MNIST dataset
    (train_images, train_labels), (test_images, test_labels), class_names = load_fashion_mnist()

    # Build the model
    model = build_model()

    # Compile and train the model
    history = compile_and_train(model, train_images, train_labels, test_images, test_labels, epochs=10)

    # Print training summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
    print("="*60)

    # Evaluate the model
    print("\nEvaluating model on test data...")
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
