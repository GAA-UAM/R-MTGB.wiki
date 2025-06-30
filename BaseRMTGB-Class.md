## Overview

**BaseRMTGB** (Base Robust Multi-Task Gradient Boosting (R-MTG)) is a base class designed to support R-MTGB models. It incorporates a novel three-stage training procedure to distinguish and optimize for shared, outliers and non-outliers, and task-specific components of the learning process. 

---

## Key Features

### Three-Stage Training:
- **Stage 1:** Shared-learning across all tasks.  
- **Stage 2:** Outlier vs. non-outlier modeling using sigmoid-weighted gradients.  
- **Stage 3:** Task-specific fine-tuning for individual tasks.

### Outlier Handling:
Uses task-specific parameters (`theta`) and sigmoid transformation to modulate the influence of outlier vs. non-outlier gradients.

### Multi-Task Awareness:
Supports stratified splitting, task-aware data preprocessing, and individualized tree ensembles per task.

### Flexible Loss Support:
Loss functions are injected via the constructor and expected to implement gradient and prediction logic (e.g., CE, MSE).

---

## Important Attributes

- `n_iter_1st`, `n_iter_2nd`, `n_iter_3rd`: Number of boosting iterations for each training stage.  
- `learning_rate`: Step size shrinkage used in updating predictions.  
- `theta`: Per-task parameter to weigh contributions of outlier/non-outlier components.  
- `estimators_`: A 3D NumPy array storing trained decision trees across iterations, tasks, and stages.

---

## Core Methods

- `fit(X, y, task_info=-1)`: Trains the model using the three-stage boosting pipeline.  
- `_fit_stage(...)`: Performs one boosting stage update for a specific task and stage.  
- `_neg_gradient(...)`: Modifies gradients using outlier or non-outlier signal.  
- `_update_prediction(...)`: Combines predictions from all stages using task-specific weights.  
- `_opt_theta(...)` / `_opt_theta_per_task(...)`: Optimize the task-specific outlier weighting parameters.  
- `_predict(X)`: Generates ensemble predictions combining meta, outlier, and task-specific components.

---