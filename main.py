"""
Fashion MNIST Image Classification with Neural Networks

Main script that orchestrates the entire machine learning pipeline:
1. Data loading and preprocessing
2. Model building
3. Model training
4. Model evaluation
5. Results visualization
"""

# Import custom modules
from data_loading import load_fashion_mnist
from model_builder import build_model
from model_trainer import compile_and_train, print_training_summary, evaluate_model
from visualizations import (
    visualize_network_architecture,
    plot_training_history,
    plot_accuracy_vs_loss,
    show_predictions,
    create_confusion_matrix,
    print_visualization_summary
)


def main():
    """Main execution function."""

    # Step 1: Load and preprocess the Fashion MNIST dataset
    (train_images, train_labels), (test_images, test_labels), class_names = load_fashion_mnist()

    # Step 2: Build the neural network model
    model = build_model()

    # Step 2.1: Visualize the network architecture
    visualize_network_architecture(model)

    # Step 3: Compile and train the model
    history = compile_and_train(
        model,
        train_images,
        train_labels,
        test_images,
        test_labels,
        epochs=10
    )

    # Step 4: Print training summary and evaluate model
    print_training_summary(history)
    evaluate_model(model, test_images, test_labels)

    # Step 5: Generate visualizations and analysis
    # 5.1: Detailed evaluation with confusion matrix and classification report
    create_confusion_matrix(model, test_images, test_labels, class_names)

    # 5.2: Make predictions on sample images
    show_predictions(model, test_images, test_labels, class_names, num_samples=12)

    # 5.3: Visualize training history
    plot_training_history(history)

    # 5.4: Plot accuracy vs loss relationship
    plot_accuracy_vs_loss(history)

    # Print summary of generated files
    print_visualization_summary()


if __name__ == "__main__":
    main()
