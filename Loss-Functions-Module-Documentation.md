# Overview
This module provides loss function classes developed for use in Robust Multi-Task Gradient Boosting (R-MTGB) for both classification and regression tasks. It supports custom loss logic with backpropagation of gradients, leaf updates in decision trees, and an ensemble prediction blending mechanism using sigmoid-weighted interpolation.

## 📦 Module Structure

- **LossFunction** (Abstract Base Class)  
  Defines the interface for all loss functions used in boosting.

- **CE** (Cross Entropy Loss)  
  For binary and multiclass classification tasks.

- **MSE** (Mean Squared Error Loss)  
  For single-output and multi-output regression.

- **_ensemble_pred**  
  A utility function for computing combined ensemble predictions.

---

## 🔧 Class: LossFunction
An abstract base class representing a generic loss function used in Robust Multi-Task Gradient Boosting (R-MTGB). All loss function implementations should inherit from this.

### Attributes
- `n_class`: Number of classes or outputs.

### Abstract Methods
- `update_terminal_regions(...)`: Updates leaf values in a regression tree.
- `negative_gradient(...)`: Computes the gradient of the loss w.r.t predictions.
- `gradient_theta(...)`: Computes the gradient w.r.t a mixing parameter theta.

---

## 🔍 Class: CE (Cross Entropy)
Implements the cross-entropy loss function for classification tasks.

### Inherits
- `LossFunction`

### Methods
- `__call__(y, raw_predictions, sample_weight=None)`: Returns the loss value.
- `update_terminal_regions(...)`: Updates tree leaves using softmax-like logic.
- `negative_gradient(y, raw_predictions, ...)`: Returns the negative gradient for boosting.
- `gradient_theta(...)`: Computes gradient w.r.t. a parameter theta.
- `get_init_raw_predictions(X, estimator)`: Produces initial log-probability predictions.
- `_update_terminal_region(...)`: Helper to update tree leaves (not always called directly).

### Notes
- Supports softmax normalization using logsumexp.
- `gradient_theta` combines predictions from different models using a sigmoid-weighted blend via `_ensemble_pred`.

---

## Class: MSE (Mean Squared Error)
Implements the MSE loss for regression tasks.

### Inherits
- `LossFunction`

### Methods
- `__call__(y, raw_predictions, sample_weight=None)`: Returns the weighted MSE.
- `update_terminal_regions(...)`: Updates tree leaves for regression.
- `negative_gradient(y, p, ...)`: Computes residuals as gradients.
- `gradient_theta(...)`: Gradient of MSE loss w.r.t. theta for ensemble blending.
- `get_init_raw_predictions(X, estimator)`: Returns predicted values as raw scores.

### Notes
- Automatically handles both single-output and multi-output regression.

---

## 🔧 Utility Function: _ensemble_pred(...)
Combines predictions from multiple sources using a weighted sigmoid blend.

### Parameters
- `sigmoid_theta`: Weighting scalar (or vector).
- `p_meta`: Base model prediction.
- `p_out, p_non_out, p_task`: Component predictions to blend.

### Returns
A composite prediction:

```python
p_meta + ((1 - sigmoid_theta) * p_non_out) + (sigmoid_theta * p_out) + p_task
