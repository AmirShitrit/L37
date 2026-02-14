"""
Model training module for Fashion MNIST classification.
"""


def compile_and_train(model, train_images, train_labels, test_images, test_labels, epochs=10):
    """
    Compile and train the model.

    Args:
        model: Keras model to train
        train_images: Training images
        train_labels: Training labels (one-hot encoded)
        test_images: Test images
        test_labels: Test labels (one-hot encoded)
        epochs: Number of training epochs (default: 10)

    Returns:
        History: Training history object containing metrics
    """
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


def print_training_summary(history):
    """
    Print a summary of training results.

    Args:
        history: Training history object
    """
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final training loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
    print("="*60)


def evaluate_model(model, test_images, test_labels):
    """
    Evaluate the model on test data.

    Args:
        model: Trained Keras model
        test_images: Test images
        test_labels: Test labels (one-hot encoded)

    Returns:
        tuple: (test_loss, test_accuracy)
    """
    print("\nEvaluating model on test data...")
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    return test_loss, test_accuracy
