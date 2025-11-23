"""
Logistic Regression Implementation from Scratch
Author: Data Science Project
Description: Complete implementation of Logistic Regression with gradient descent
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


class LogisticRegression:
    """
    Logistic Regression classifier implemented from scratch using gradient descent.
    
    Parameters:
    -----------
    learning_rate : float, default=0.01
        Learning rate for gradient descent
    n_iterations : int, default=10000
        Number of iterations for training
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=10000):
        self.lr = learning_rate
        self.n_iters = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []
    
    def sigmoid(self, z):
        """
        Sigmoid activation function
        
        Parameters:
        -----------
        z : array-like
            Linear combination of weights and features
            
        Returns:
        --------
        array-like : Sigmoid transformed values
        """
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    def compute_loss(self, y_true, y_pred):
        """
        Compute binary cross-entropy loss
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted probabilities
            
        Returns:
        --------
        float : Loss value
        """
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    def fit(self, X, y):
        """
        Train the logistic regression model using gradient descent
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        """
        n_samples, n_features = X.shape
        
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for i in range(self.n_iters):
            # Forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)
            
            # Compute loss
            loss = self.compute_loss(y, y_predicted)
            self.loss_history.append(loss)
            
            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            
            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            # Print progress
            if (i + 1) % 1000 == 0:
                print(f"Iteration {i + 1}/{self.n_iters}, Loss: {loss:.4f}")
    
    def predict_proba(self, X):
        """
        Predict probability estimates
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test data
            
        Returns:
        --------
        array-like : Predicted probabilities
        """
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)
    
    def predict(self, X, threshold=0.5):
        """
        Predict class labels
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test data
        threshold : float, default=0.5
            Classification threshold
            
        Returns:
        --------
        array-like : Predicted class labels
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)


def generate_synthetic_data(n_samples=10000, n_features=20, test_size=0.2):
    """
    Generate synthetic 2D dataset for binary classification
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    test_size : float
        Proportion of test set
        
    Returns:
    --------
    tuple : X_train, X_test, y_train, y_test
    """
    print("\n" + "="*60)
    print("GENERATING SYNTHETIC DATASET")
    print("="*60)
    
    # Generate features from normal distribution
    X = np.random.randn(n_samples, n_features)
    
    # Create non-linear decision boundary
    # Combine features to create complex patterns
    z = (3 * X[:, 0] + 2 * X[:, 1] - 1.5 * X[:, 2] + 
         0.5 * X[:, 3] * X[:, 4] + 
         0.3 * np.sin(X[:, 5]) + 
         np.random.randn(n_samples) * 0.5)
    
    # Convert to binary labels using sigmoid
    prob = 1 / (1 + np.exp(-z))
    y = (prob > 0.5).astype(int)
    
    print(f"Dataset size: {n_samples} samples")
    print(f"Number of features: {n_features}")
    print(f"Class distribution: Class 0: {np.sum(y == 0)}, Class 1: {np.sum(y == 1)}")
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def evaluate_model(y_true, y_pred, y_proba):
    """
    Calculate and display evaluation metrics
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_proba : array-like
        Predicted probabilities
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION METRICS")
    print("="*60)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return accuracy, precision, recall, cm


def visualize_results(model, X_test, y_test, y_pred, cm):
    """
    Create visualizations for model performance
    
    Parameters:
    -----------
    model : LogisticRegression
        Trained model
    X_test : array-like
        Test features
    y_test : array-like
        True labels
    y_pred : array-like
        Predicted labels
    cm : array-like
        Confusion matrix
    """
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Loss History
    axes[0, 0].plot(model.loss_history, color='blue', linewidth=2)
    axes[0, 0].set_xlabel('Iteration', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training Loss History', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                cbar_kws={'label': 'Count'})
    axes[0, 1].set_xlabel('Predicted Label', fontsize=12)
    axes[0, 1].set_ylabel('True Label', fontsize=12)
    axes[0, 1].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    # 3. Prediction Distribution
    y_proba = model.predict_proba(X_test)
    axes[1, 0].hist(y_proba[y_test == 0], bins=50, alpha=0.6, label='Class 0', 
                    color='red', edgecolor='black')
    axes[1, 0].hist(y_proba[y_test == 1], bins=50, alpha=0.6, label='Class 1', 
                    color='green', edgecolor='black')
    axes[1, 0].axvline(x=0.5, color='black', linestyle='--', linewidth=2, 
                       label='Threshold (0.5)')
    axes[1, 0].set_xlabel('Predicted Probability', fontsize=12)
    axes[1, 0].set_ylabel('Frequency', fontsize=12)
    axes[1, 0].set_title('Prediction Probability Distribution', fontsize=14, 
                         fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Decision Boundary (2D projection)
    # Use first two features for visualization
    axes[1, 1].scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], 
                       c='red', alpha=0.5, label='Class 0', edgecolors='black', s=50)
    axes[1, 1].scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], 
                       c='green', alpha=0.5, label='Class 1', edgecolors='black', s=50)
    
    # Plot decision boundary
    x_min, x_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
    y_min, y_max = X_test[:, 1].min() - 1, X_test[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    
    # Create feature matrix with zeros for other features
    grid_features = np.zeros((xx.ravel().shape[0], X_test.shape[1]))
    grid_features[:, 0] = xx.ravel()
    grid_features[:, 1] = yy.ravel()
    
    Z = model.predict_proba(grid_features)
    Z = Z.reshape(xx.shape)
    
    axes[1, 1].contourf(xx, yy, Z, alpha=0.3, levels=20, cmap='RdYlGn')
    axes[1, 1].contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
    axes[1, 1].set_xlabel('Feature 1', fontsize=12)
    axes[1, 1].set_ylabel('Feature 2', fontsize=12)
    axes[1, 1].set_title('Decision Boundary (2D Projection)', fontsize=14, 
                         fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('logistic_regression_results.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'logistic_regression_results.png'")
    plt.show()


def main():
    """
    Main execution function
    """
    print("\n" + "="*60)
    print("LOGISTIC REGRESSION FROM SCRATCH")
    print("Implementation on Synthetic Data")
    print("="*60)
    
    # 1. Generate synthetic dataset
    X_train, X_test, y_train, y_test = generate_synthetic_data(
        n_samples=10000, 
        n_features=20, 
        test_size=0.2
    )
    
    # 2. Standardize features
    print("\n" + "="*60)
    print("FEATURE SCALING")
    print("="*60)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Features standardized using StandardScaler")
    
    # 3. Train logistic regression model
    print("\n" + "="*60)
    print("TRAINING LOGISTIC REGRESSION MODEL")
    print("="*60)
    model = LogisticRegression(learning_rate=0.01, n_iterations=10000)
    model.fit(X_train_scaled, y_train)
    
    # 4. Make predictions
    print("\n" + "="*60)
    print("MAKING PREDICTIONS")
    print("="*60)
    y_train_pred = model.predict(X_train_scaled, threshold=0.5)
    y_test_pred = model.predict(X_test_scaled, threshold=0.5)
    y_test_proba = model.predict_proba(X_test_scaled)
    
    # 5. Evaluate model
    print("\nTraining Set Performance:")
    evaluate_model(y_train, y_train_pred, model.predict_proba(X_train_scaled))
    
    print("\nTest Set Performance:")
    accuracy, precision, recall, cm = evaluate_model(y_test, y_test_pred, y_test_proba)
    
    # 6. Visualize results
    visualize_results(model, X_test_scaled, y_test, y_test_pred, cm)
    
    # 7. Display summary
    print("\n" + "="*60)
    print("PROJECT SUMMARY")
    print("="*60)
    print(f"Final Test Accuracy:  {accuracy:.4f}")
    print(f"Final Test Precision: {precision:.4f}")
    print(f"Final Test Recall:    {recall:.4f}")
    print(f"Total Training Iterations: {model.n_iters}")
    print(f"Final Training Loss: {model.loss_history[-1]:.4f}")
    print("\nProject completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
