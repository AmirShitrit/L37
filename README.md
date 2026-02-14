# Fashion MNIST Neural Network Classifier

A complete neural network implementation for classifying Fashion MNIST images using TensorFlow/Keras.

## 📋 Project Overview

This project implements a feedforward neural network to classify 10 different types of fashion items from the Fashion MNIST dataset. The model achieves approximately **88% accuracy** on the test set.

### Fashion Categories
1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## 🏗️ Architecture

- **Input Layer**: 784 neurons (28×28 flattened images)
- **Hidden Layer**: 128 neurons with ReLU activation
- **Output Layer**: 10 neurons with Softmax activation
- **Total Parameters**: 101,770 trainable parameters

## 📁 Project Structure

```
L37/
├── main.py                      # Main execution script
├── data_loading.py              # Data loading and preprocessing
├── model_builder.py             # Neural network architecture
├── model_trainer.py             # Model compilation and training
├── visualizations.py            # Visualization functions
├── requirements.txt             # Project dependencies
├── PROMPTS.md                   # Development conversation history
├── README.md                    # This file
└── Generated outputs:
    ├── network_architecture.png # Model architecture diagram
    ├── training_history.png     # Training/validation curves
    ├── accuracy_vs_loss.png     # Accuracy vs loss relationship
    ├── sample_predictions.png   # Sample prediction results
    └── confusion_matrix.png     # Confusion matrix heatmap
```

## 🚀 Installation

### Option 1: Using uv (Recommended - Faster)
```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv pip install -r requirements.txt
```

### Option 2: Using pip
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 💻 Usage

### Run the complete pipeline:
```bash
python main.py
```

This will:
1. Load and preprocess the Fashion MNIST dataset
2. Build the neural network model
3. Visualize the network architecture
4. Train the model for 10 epochs
5. Evaluate the model performance
6. Generate all visualization outputs

### Import and use individual modules:
```python
from data_loading import load_fashion_mnist
from model_builder import build_model
from model_trainer import compile_and_train
from visualizations import create_confusion_matrix

# Load data
(train_images, train_labels), (test_images, test_labels), class_names = load_fashion_mnist()

# Build and train model
model = build_model()
history = compile_and_train(model, train_images, train_labels, test_images, test_labels)

# Generate confusion matrix
create_confusion_matrix(model, test_images, test_labels, class_names)
```

## 📊 Results

### Model Performance
- **Training Accuracy**: ~91%
- **Test Accuracy**: ~88%
- **Training Time**: ~2 minutes on CPU (10 epochs)

### Best Performing Classes
- Trouser: 98.1% accuracy
- Bag: 96.3% accuracy
- Sandal: 97.5% accuracy

### Most Challenging Classes
- Shirt: 64.5% accuracy (often confused with T-shirt/top)
- Coat: 85.8% accuracy (confused with Pullover)

## 🔧 Customization

### Change number of epochs:
```python
history = compile_and_train(model, train_images, train_labels,
                            test_images, test_labels, epochs=20)
```

### Modify network architecture:
Edit `model_builder.py`:
```python
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(256, activation='relu'),  # Increase neurons
    keras.layers.Dropout(0.2),                   # Add dropout
    keras.layers.Dense(128, activation='relu'),  # Add layer
    keras.layers.Dense(10, activation='softmax')
])
```

## 📈 Visualizations

The project generates 5 comprehensive visualizations that provide insights into the model architecture, training process, and performance.

---

### 1. Network Architecture Diagram

![Network Architecture](network_architecture.png)

**Description**: Visual representation of the neural network structure showing all three layers with their connections.

**Key Features**:
- **Input Layer (Blue)**: 784 neurons representing the flattened 28×28 pixel image
- **Hidden Layer (Green)**: 128 neurons with ReLU activation for learning complex patterns
- **Output Layer (Red)**: 10 neurons with Softmax activation for classification probabilities
- **Connections**: Gray lines show sample connections between layers (simplified for clarity)
- **Parameters**: Total of 101,770 trainable parameters

**Insights**:
- The architecture is simple yet effective for this classification task
- The single hidden layer provides sufficient capacity to learn distinguishing features
- Each layer's neuron count is optimized for the balance between complexity and overfitting

---

### 2. Training History

![Training History](training_history.png)

**Description**: Dual plots showing how accuracy and loss metrics evolve during training over 10 epochs.

**Left Plot - Model Accuracy**:
- **Blue line**: Training accuracy (reaches ~91%)
- **Orange line**: Validation accuracy (reaches ~88%)
- Shows steady improvement with minimal overfitting (small gap between lines)
- Accuracy plateaus around epoch 8-9, indicating convergence

**Right Plot - Model Loss**:
- **Blue line**: Training loss (decreases to ~0.24)
- **Orange line**: Validation loss (decreases to ~0.34)
- Consistent decrease in both metrics indicates healthy learning
- The gap between training and validation loss is acceptable

**Insights**:
- Model learns effectively without significant overfitting
- The validation metrics closely follow training metrics, suggesting good generalization
- Training could potentially continue for a few more epochs but benefits would be marginal

---

### 3. Accuracy vs Loss Relationship

![Accuracy vs Loss](accuracy_vs_loss.png)

**Description**: Scatter plots demonstrating the inverse relationship between accuracy and loss during training, with color progression showing epoch evolution.

**Left Plot - Training Data**:
- Shows how training accuracy improves from 82% to 91% as loss decreases from 0.50 to 0.24
- Nearly linear negative correlation demonstrates consistent learning
- Color gradient (dark to light) represents progression from epoch 0 to 9

**Right Plot - Validation Data**:
- Validation accuracy improves from 84% to 88% as loss decreases from 0.44 to 0.34
- Similar pattern to training data, confirming model generalization
- The trajectory is smooth, indicating stable training dynamics

**Insights**:
- The strong negative correlation between loss and accuracy confirms the model is learning effectively
- Both training and validation follow similar patterns, indicating no overfitting
- The smooth progression suggests stable gradient descent optimization

---

### 4. Sample Predictions

![Sample Predictions](sample_predictions.png)

**Description**: Visual display of 12 test images with their true labels, predicted labels, and confidence scores.

**Layout**: 3×4 grid showing actual fashion item images

**Information Displayed**:
- **True Label**: The actual category of the item (shown in green when correct, red when incorrect)
- **Predicted Label**: What the model classified the item as
- **Confidence Score**: Model's certainty in its prediction (0-100%)

**Typical Results**:
- Most predictions show 95-100% confidence
- Green titles indicate correct predictions
- Red titles (if any) indicate misclassifications
- Common high-confidence categories: Trouser, Sandal, Sneaker, Bag

**Insights**:
- The model makes confident predictions on most items
- Distinct categories (footwear, bags, trousers) achieve near-perfect recognition
- Similar items (shirts, coats, pullovers) occasionally cause confusion
- High confidence scores correlate with correct predictions

---

### 5. Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

**Description**: Heatmap showing detailed classification performance for each of the 10 fashion categories with accompanying classification report.

**How to Read**:
- **Rows**: True labels (actual categories)
- **Columns**: Predicted labels (model predictions)
- **Diagonal**: Correct predictions (darker blue = more correct predictions)
- **Off-diagonal**: Misclassifications (lighter colors)
- **Numbers**: Count of predictions for each combination

**Performance Breakdown**:

**Excellent Performance (>95% accuracy)**:
- **Trouser**: 981/1000 correct (98.1%) - Almost perfect recognition
- **Sandal**: 975/1000 correct (97.5%) - Clear distinctive features
- **Bag**: 963/1000 correct (96.3%) - Unique shape characteristics

**Good Performance (90-95% accuracy)**:
- **Sneaker**: 943/1000 correct (94.3%)
- **Ankle boot**: 937/1000 correct (93.7%)
- **Dress**: 899/1000 correct (89.9%)

**Moderate Performance (85-90% accuracy)**:
- **Coat**: 858/1000 correct (85.8%)
- **T-shirt/top**: 822/1000 correct (82.2%)

**Challenging Categories (<80% accuracy)**:
- **Pullover**: 783/1000 correct (78.3%)
- **Shirt**: 645/1000 correct (64.5%) - Most challenging class

**Common Confusion Patterns**:
1. **Shirt ↔ T-shirt/top**: 114 shirts misclassified as T-shirts (similar upper body shape)
2. **Coat ↔ Pullover**: 76 coats misclassified as pullovers (similar silhouettes)
3. **Pullover ↔ Coat**: 123 pullovers misclassified as coats (overlapping features)
4. **Shirt ↔ Coat**: 120 shirts misclassified as coats (similar coverage)

**Classification Report Metrics**:
- **Overall Accuracy**: 88.06%
- **Macro Average Precision**: 88.08%
- **Macro Average Recall**: 88.06%
- **Macro Average F1-Score**: 88.00%

**Insights**:
- Model excels at categories with distinct shapes (trousers, bags, footwear)
- Upper-body garments are more challenging due to similar silhouettes
- The confusion is logical - misclassifications occur between visually similar categories
- Performance is well-balanced across most classes (no severe class imbalance issues)

---

### Summary of Visualizations

All visualizations work together to provide a complete picture of:
- **What** the model learns (architecture)
- **How** it learns (training dynamics)
- **How well** it performs (metrics and confusion matrix)
- **Where** it succeeds and struggles (predictions and confusion patterns)

These visualizations are automatically generated when running `main.py` and saved as PNG files in the project directory.

## 🧪 Requirements

- Python 3.12+
- TensorFlow 2.20.0
- NumPy 2.4.2
- Matplotlib 3.10.8
- scikit-learn 1.8.0
- seaborn 0.13.2

See `requirements.txt` for complete list.

## 📝 Dataset

The Fashion MNIST dataset consists of:
- **Training set**: 60,000 images
- **Test set**: 10,000 images
- **Image size**: 28×28 grayscale pixels
- **Classes**: 10 fashion categories

Dataset is automatically downloaded via `keras.datasets.fashion_mnist`.

## 🤝 Contributing

This project was developed as a learning exercise. Feel free to:
- Experiment with different architectures
- Add new visualization types
- Improve model performance
- Add data augmentation

## 📄 License

This project is available for educational and personal use.

## 🙏 Acknowledgments

- Fashion MNIST dataset by Zalando Research
- TensorFlow/Keras framework
- Developed with guidance from Claude Code

---

**Last Updated**: February 2026
