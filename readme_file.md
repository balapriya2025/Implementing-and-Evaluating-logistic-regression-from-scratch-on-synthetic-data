# Logistic Regression from Scratch on Synthetic Data

## Project Overview

This project implements **Logistic Regression** from scratch using only NumPy for numerical operations, without relying on scikit-learn for model training. The implementation includes gradient descent optimization, comprehensive evaluation metrics, and detailed visualizations.

## Features

✅ **Complete Implementation from Scratch**
- Sigmoid activation function
- Binary cross-entropy loss calculation
- Gradient descent optimization
- No scikit-learn for model training

✅ **Synthetic Data Generation**
- 10,000 samples with 20 features
- Complex non-linear decision boundary
- Perfectly linearly separable classes
- Balanced class distribution

✅ **Comprehensive Evaluation**
- Accuracy, Precision, Recall metrics
- Confusion matrix analysis
- Training and test set performance

✅ **Rich Visualizations**
- Training loss history curve
- Confusion matrix heatmap
- Prediction probability distribution
- 2D decision boundary projection

## Project Structure

```
logistic-regression-project/
│
├── logistic_regression.py       # Main implementation file
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── project_summary.md            # Detailed project summary
└── logistic_regression_results.png  # Generated visualizations
```

## Requirements

- Python 3.7+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn (for data splitting and metrics only)

## Installation

1. **Clone or download the project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

Run the main script:

```bash
python logistic_regression.py
```

The script will:
1. Generate a synthetic dataset (10,000 samples, 20 features)
2. Split data into training (80%) and test (20%) sets
3. Standardize features using StandardScaler
4. Train the logistic regression model using gradient descent
5. Evaluate performance with multiple metrics
6. Generate and save visualizations

## Implementation Details

### Logistic Regression Class

The `LogisticRegression` class includes:

- **`sigmoid(z)`**: Applies sigmoid activation function
- **`compute_loss(y_true, y_pred)`**: Calculates binary cross-entropy loss
- **`fit(X, y)`**: Trains model using gradient descent
- **`predict_proba(X)`**: Returns probability estimates
- **`predict(X, threshold)`**: Returns binary class predictions

### Key Parameters

- **Learning Rate**: 0.01
- **Iterations**: 10,000
- **Classification Threshold**: 0.5
- **Random Seed**: 42 (for reproducibility)

### Mathematical Formulation

**Sigmoid Function**:
```
σ(z) = 1 / (1 + e^(-z))
```

**Hypothesis Function**:
```
h(x) = σ(w^T x + b)
```

**Cost Function (Binary Cross-Entropy)**:
```
J(w,b) = -(1/m) Σ [y*log(h(x)) + (1-y)*log(1-h(x))]
```

**Gradient Descent Update**:
```
w := w - α * ∂J/∂w
b := b - α * ∂J/∂b
```

## Output

The program generates:

1. **Console Output**:
   - Training progress (every 1000 iterations)
   - Dataset statistics
   - Performance metrics
   - Confusion matrix

2. **Visualization File**: `logistic_regression_results.png`
   - Training loss history
   - Confusion matrix heatmap
   - Prediction probability distribution
   - Decision boundary (2D projection)

## Expected Results

With the default configuration, you should achieve:
- **Accuracy**: ~85-90%
- **Precision**: ~85-90%
- **Recall**: ~85-90%

Results may vary slightly due to random data generation.

## Code Quality

- Clean, well-documented code with docstrings
- Type hints and parameter descriptions
- Modular design with separate functions
- Professional formatting and structure
- Error handling and numerical stability

## Learning Objectives

This project demonstrates understanding of:
- Logistic regression fundamentals
- Gradient descent optimization
- Binary classification metrics
- Data preprocessing and scaling
- Model evaluation techniques
- Scientific visualization with Python

## Troubleshooting

**Issue**: Numerical overflow warnings
- **Solution**: The sigmoid function includes clipping to prevent overflow

**Issue**: Model not converging
- **Solution**: Adjust learning rate or increase iterations

**Issue**: Poor performance
- **Solution**: Check data scaling and class balance

## Future Enhancements

- [ ] Add regularization (L1/L2)
- [ ] Implement mini-batch gradient descent
- [ ] Add cross-validation
- [ ] Support for multiclass classification
- [ ] ROC curve and AUC metrics
- [ ] Feature importance analysis

## Author

Data Science Project - Cultus Skills Center

## License

This project is for educational purposes.

## Acknowledgments

- NumPy for numerical computing
- Scikit-learn for metrics and utilities
- Matplotlib and Seaborn for visualizations

---

**Note**: This implementation uses only NumPy for the core algorithm. Scikit-learn is used solely for data splitting, preprocessing, and evaluation metrics, not for training the logistic regression model.
