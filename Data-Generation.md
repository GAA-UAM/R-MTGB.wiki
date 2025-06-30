# Overview

This script generates synthetic datasets for multi-task learning scenarios with configurable parameters such as the number of tasks, feature dimensions, training and testing samples per task, and the number of outlier tasks.

The generated data is saved in organized directories for different scenarios and subdirectories representing separate dataset batches.

# Key Parameters

- **num_tasks:** Number of distinct tasks (e.g., 10).
- **num_dims:** Number of features per instance (e.g., 5).
- **num_train_per_task:** Number of training samples per task (e.g., 300).
- **num_test_per_task:** Number of test samples per task (e.g., 1000).
- **num_outlier_tasks:** Number of tasks designated as outliers (e.g., 2).
- **num_instances:** Total samples per task (train + test).

# Directory Structure

Data is saved in a base directory named as:  
`SyntheticDataset`

Within this base directory, subdirectories numbered 1 to 100 are created to represent dataset batches. Each batch contains subfolders `clf` (classification) and `reg` (regression) to save respective datasets.

# Workflow

1. Set a random seed per batch for reproducibility.  
2. Generate dataset using `GenerateDataset` class from `func_gen`.  
3. Split data per task into training and testing sets using `train_test_split`.  
4. Save CSV files for training and testing datasets separately, labeled by task type and scenario.


```python
import os
import numpy as np
import pandas as pd
from DataUtils.func_gen import GenerateDataset
from sklearn.model_selection import train_test_split

if __name__ == "__main__":

    original_dir = os.getcwd()
    num_tasks = 10
    num_dims = 5
    num_train_per_task = 300
    num_test_per_task = 1000
    num_outlier_tasks = 2
    num_instances = num_train_per_task + num_test_per_task

    base_dir = f"SyntheticDataset"

    if not os.path.exists(base_dir):
        os.mkdir(base_dir)

    for scenario in [4]:
        for i, subdir in enumerate(range(1, 101)):
            np.random.seed(i)
            scenario_name = "scenario_" + str(scenario)
            dir_path = os.path.join(base_dir, str(subdir))
            os.makedirs(dir_path, exist_ok=True)
            os.chdir(dir_path)
            os.mkdir("clf")
            os.mkdir("reg")

            for regression in [False]:  # set True for regression datasets if needed
                gen_data = GenerateDataset(scenario)
                df = gen_data(
                    regression=regression,
                    num_dims=num_dims,
                    num_tasks=num_tasks,
                    num_instances=num_instances,
                    num_outlier_tasks=num_outlier_tasks,
                )

                train_dfs, test_dfs = [], []
                for task_id in df["Task"].unique():
                    task_df = df[df["Task"] == task_id]

                    train_task_df, test_task_df = train_test_split(
                        task_df,
                        train_size=num_train_per_task,
                        test_size=num_test_per_task,
                        random_state=int(i),
                    )

                    train_dfs.append(train_task_df)
                    test_dfs.append(test_task_df)

                    train_df = pd.concat(train_dfs)
                    test_df = pd.concat(test_dfs)

                train_df.to_csv(f"train_{'reg' if regression else 'clf'}_{scenario}.csv")
                test_df.to_csv(f"test_{'reg' if regression else 'clf'}_{scenario}.csv")
            os.chdir(original_dir)
```