# Overview
This script demonstrates training and evaluation of a Robust multi-task gradient boosting model (R-MTGB) on synthetic datasets.

It supports splitting features and task information, loading datasets, training the model with custom hyperparameters, and evaluating prediction performance using mean squared error (MSE).

# Key Functions

- **_split_task(X, task_info)**  
  Splits feature matrix `X` into data features and task identifiers, mapping tasks to unique integer indices.

- **extract_data(path, clf, scenario, train)**  
  Loads CSV dataset based on classification/regression mode, scenario number, and whether it is training or test data.

- **data_pre_split(df)**  
  Extracts feature matrix `X`, target vector `y`, and task vector `Task` from the dataframe.

# Model Parameters

- **max_depth:** Tree depth for base learners.

- **n_iter_1st, n_iter_2nd, n_iter_3rd:** Iterations for different stages of the boosting process.

- **subsample:** Fraction of samples used per iteration.

- **learning_rate:** Step size for boosting.

# Workflow

1. Load train and test datasets from CSV files.  
2. Preprocess datasets to separate features, targets, and tasks.  
3. Instantiate and fit `MTGBRegressor` using combined feature and task info.  
4. Predict on test data and calculate mean squared error.

```python
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
import os
from Models.rmtgb import RMTGBRegressor


def _split_task(X, task_info):
    unique_values = np.unique(X[:, task_info])
    mapping = {value: index for index, value in enumerate(unique_values)}
    X[:, task_info] = [mapping[value] for value in X[:, task_info]]

    X_task = X[:, task_info]
    X_data = np.delete(X, task_info, axis=1).astype(float)
    return X_data, X_task

def extract_data(path, clf, scenario, train):
    clf_ = "clf_" if clf else "reg_"
    pre_title = "train_" if train else "test_"
    title = pre_title + clf_ + f"{scenario}.csv"

    df = pd.read_csv(os.path.join(path, title))
    df = df.iloc[:, 1:]  # remove index column
    return df

def data_pre_split(df):
    X = df[[f"Feature {i}" for i in range(0, 1)]].values
    y = df.Target
    Task = df.Task
    return X, y, Task

# Example data loading paths (adjust accordingly)
df_train = pd.read_csv(r"path/to/train_reg.csv")
df_test = pd.read_csv(r"path/to/test_reg.csv")

x_train, y_train, task_train = data_pre_split(df_train)
x_test, y_test, task_test = data_pre_split(df_test)

# Model hyperparameters
n_iter_1st = 10
n_iter_2nd = 50
n_iter_3rd = 10
learning_rate = 1.0

model = RMTGBRegressor(
    max_depth=1,
    n_iter_1st=n_iter_1st,
    n_iter_2nd=n_iter_2nd,
    n_iter_3rd=n_iter_3rd,
    subsample=1.0,
    max_features=None,
    learning_rate=learning_rate,
    random_state=1,
)

model.fit(np.column_stack((x_train, task_train)), y_train, task_info=-1)
prediction = model_mt.predict(np.column_stack((x_test, task_test)))

print("Proposed model MSE:", mean_squared_error(prediction, y_test))

```