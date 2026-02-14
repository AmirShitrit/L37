"""
Visualization module for Fashion MNIST classification results.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.patches as mpatches


def visualize_network_architecture(model):
    """
    Visualize the neural network architecture using matplotlib.

    Args:
        model: Keras model to visualize
    """
    print("\nGenerating network architecture visualization...")

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.axis('off')

    # Define layer information
    layers = [
        {'name': 'Input Layer\n(Flatten)', 'neurons': 784, 'shape': '28×28', 'activation': None},
        {'name': 'Hidden Layer\n(Dense)', 'neurons': 128, 'shape': '128', 'activation': 'ReLU'},
        {'name': 'Output Layer\n(Dense)', 'neurons': 10, 'shape': '10', 'activation': 'Softmax'}
    ]

    # Define positions
    layer_positions = [0.15, 0.5, 0.85]

    # Colors for different layers
    colors = ['#3498db', '#2ecc71', '#e74c3c']

    # Maximum neurons to display per layer
    max_display = 16

    # Draw each layer
    for idx, (pos_x, layer_info, color) in enumerate(zip(layer_positions, layers, colors)):
        neurons = layer_info['neurons']
        display_neurons = min(neurons, max_display)

        # Calculate neuron positions
        neuron_spacing = 0.6 / display_neurons
        start_y = 0.5 - (display_neurons * neuron_spacing) / 2

        # Draw neurons
        neuron_positions = []
        for i in range(display_neurons):
            y_pos = start_y + i * neuron_spacing

            # Draw neuron circle
            circle = mpatches.Circle((pos_x, y_pos), 0.012,
                                    color=color, ec='black', linewidth=2, zorder=3)
            ax.add_patch(circle)
            neuron_positions.append(y_pos)

        # If there are more neurons than displayed, show ellipsis
        if neurons > max_display:
            ax.text(pos_x, start_y - 0.03, '⋮', fontsize=24,
                   ha='center', va='center', fontweight='bold')

        # Draw layer label
        label_y = 0.85
        ax.text(pos_x, label_y, layer_info['name'],
               fontsize=14, ha='center', va='center',
               fontweight='bold', color=color,
               bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                        edgecolor=color, linewidth=2))

        # Draw neuron count
        ax.text(pos_x, 0.78, f'{neurons} neurons',
               fontsize=11, ha='center', va='center', style='italic')

        # Draw shape
        ax.text(pos_x, 0.73, f'Shape: ({layer_info["shape"]})',
               fontsize=10, ha='center', va='center', color='gray')

        # Draw activation function
        if layer_info['activation']:
            ax.text(pos_x, 0.10, f'Activation: {layer_info["activation"]}',
                   fontsize=11, ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor=color,
                            edgecolor='black', alpha=0.3, linewidth=1))

        # Store positions for connections
        layer_info['x'] = pos_x
        layer_info['neuron_y'] = neuron_positions

    # Draw connections between layers
    for i in range(len(layers) - 1):
        current_layer = layers[i]
        next_layer = layers[i + 1]

        # Draw sample connections (not all, to avoid clutter)
        num_connections = min(len(current_layer['neuron_y']), len(next_layer['neuron_y']))
        sample_indices = np.linspace(0, num_connections-1, min(8, num_connections), dtype=int)

        for idx in sample_indices:
            for jdx in range(min(3, len(next_layer['neuron_y']))):
                ax.plot([current_layer['x'], next_layer['x']],
                       [current_layer['neuron_y'][idx], next_layer['neuron_y'][jdx]],
                       'gray', alpha=0.2, linewidth=0.5, zorder=1)

    # Add parameter information
    total_params = sum([layer.count_params() for layer in model.layers])
    param_text = f"Total Parameters: {total_params:,}\n"
    param_text += f"Trainable Parameters: {total_params:,}"

    ax.text(0.5, 0.02, param_text,
           fontsize=12, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='lightgray',
                    edgecolor='black', linewidth=2))

    # Add title
    ax.text(0.5, 0.95, 'Neural Network Architecture',
           fontsize=18, ha='center', va='center', fontweight='bold',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow',
                    edgecolor='black', linewidth=2))

    # Add input/output labels
    ax.text(0.15, 0.03, 'INPUT:\n28×28 Image\n(784 pixels)',
           fontsize=10, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#3498db',
                    alpha=0.3, edgecolor='black', linewidth=1))

    ax.text(0.85, 0.03, 'OUTPUT:\n10 Classes\n(Fashion Items)',
           fontsize=10, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#e74c3c',
                    alpha=0.3, edgecolor='black', linewidth=1))

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig('network_architecture.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("Saved: network_architecture.png")
    plt.close()


def plot_training_history(history):
    """
    Plot training and validation accuracy/loss over epochs.

    Args:
        history: Training history object
    """
    print("\nGenerating training history plots...")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy', marker='o')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
    axes[0].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)

    # Plot loss
    axes[1].plot(history.history['loss'], label='Training Loss', marker='o')
    axes[1].plot(history.history['val_loss'], label='Validation Loss', marker='s')
    axes[1].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("Saved: training_history.png")
    plt.close()


def plot_accuracy_vs_loss(history):
    """
    Plot how accuracy improves as loss decreases.

    Args:
        history: Training history object
    """
    print("\nGenerating accuracy vs loss plot...")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Training: Accuracy vs Loss
    axes[0].scatter(history.history['loss'], history.history['accuracy'],
                   c=range(len(history.history['loss'])), cmap='viridis',
                   s=100, alpha=0.7, edgecolors='black')
    axes[0].plot(history.history['loss'], history.history['accuracy'],
                'k--', alpha=0.3, linewidth=1)
    axes[0].set_title('Training: Accuracy vs Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Loss', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # Add colorbar to show epoch progression
    scatter1 = axes[0].scatter(history.history['loss'], history.history['accuracy'],
                              c=range(len(history.history['loss'])), cmap='viridis',
                              s=100, alpha=0.7, edgecolors='black')
    cbar1 = plt.colorbar(scatter1, ax=axes[0])
    cbar1.set_label('Epoch', fontsize=10)

    # Validation: Accuracy vs Loss
    axes[1].scatter(history.history['val_loss'], history.history['val_accuracy'],
                   c=range(len(history.history['val_loss'])), cmap='viridis',
                   s=100, alpha=0.7, edgecolors='black')
    axes[1].plot(history.history['val_loss'], history.history['val_accuracy'],
                'k--', alpha=0.3, linewidth=1)
    axes[1].set_title('Validation: Accuracy vs Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Loss', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    # Add colorbar to show epoch progression
    scatter2 = axes[1].scatter(history.history['val_loss'], history.history['val_accuracy'],
                              c=range(len(history.history['val_loss'])), cmap='viridis',
                              s=100, alpha=0.7, edgecolors='black')
    cbar2 = plt.colorbar(scatter2, ax=axes[1])
    cbar2.set_label('Epoch', fontsize=10)

    plt.tight_layout()
    plt.savefig('accuracy_vs_loss.png', dpi=300, bbox_inches='tight')
    print("Saved: accuracy_vs_loss.png")
    plt.close()


def show_predictions(model, test_images, test_labels, class_names, num_samples=12):
    """
    Make predictions on sample images and display them.

    Args:
        model: Trained Keras model
        test_images: Test images
        test_labels: Test labels (one-hot encoded)
        class_names: List of class names
        num_samples: Number of samples to display (default: 12)
    """
    print("\nMaking predictions on sample images...")

    # Get predictions for test set
    predictions = model.predict(test_images[:num_samples], verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(test_labels[:num_samples], axis=1)

    # Create subplot
    fig, axes = plt.subplots(3, 4, figsize=(15, 12))
    axes = axes.ravel()

    for i in range(num_samples):
        axes[i].imshow(test_images[i], cmap='gray')
        predicted_class = class_names[predicted_labels[i]]
        true_class = class_names[true_labels[i]]
        confidence = predictions[i][predicted_labels[i]] * 100

        # Color: green if correct, red if incorrect
        color = 'green' if predicted_labels[i] == true_labels[i] else 'red'

        axes[i].set_title(f'True: {true_class}\nPred: {predicted_class}\nConf: {confidence:.1f}%',
                         fontsize=10, color=color, fontweight='bold')
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('sample_predictions.png', dpi=300, bbox_inches='tight')
    print("Saved: sample_predictions.png")
    plt.close()

    # Print detailed predictions
    print("\nDetailed predictions for sample images:")
    print("-" * 80)
    for i in range(num_samples):
        status = "✓ CORRECT" if predicted_labels[i] == true_labels[i] else "✗ WRONG"
        print(f"Image {i+1}: True={class_names[true_labels[i]]:15s} | "
              f"Predicted={class_names[predicted_labels[i]]:15s} | "
              f"Confidence={predictions[i][predicted_labels[i]]*100:5.1f}% | {status}")


def create_confusion_matrix(model, test_images, test_labels, class_names):
    """
    Create and display confusion matrix.

    Args:
        model: Trained Keras model
        test_images: Test images
        test_labels: Test labels (one-hot encoded)
        class_names: List of class names
    """
    print("\nGenerating confusion matrix...")

    # Get predictions for entire test set
    predictions = model.predict(test_images, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(test_labels, axis=1)

    # Create confusion matrix
    cm = confusion_matrix(true_labels, predicted_labels)

    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Saved: confusion_matrix.png")
    plt.close()

    # Print classification report
    print("\nClassification Report:")
    print("=" * 80)
    print(classification_report(true_labels, predicted_labels,
                               target_names=class_names, digits=4))


def print_visualization_summary():
    """Print summary of all generated visualization files."""
    print("\n" + "="*80)
    print("All visualizations completed! Generated files:")
    print("  - network_architecture.png: Neural network architecture diagram")
    print("  - training_history.png: Training/validation accuracy and loss over epochs")
    print("  - accuracy_vs_loss.png: How accuracy improves as loss decreases")
    print("  - sample_predictions.png: Predictions on 12 sample images")
    print("  - confusion_matrix.png: Confusion matrix with classification report")
    print("="*80)
