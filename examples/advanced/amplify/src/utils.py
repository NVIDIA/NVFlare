# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Utility functions for AMPLIFY federated learning.
"""

import csv
import os

import numpy as np
import torch
from datasets import Features, Value, load_dataset

# Predictions spanning less than 1% of the label spread are effectively constant for this
# example. Pearson's r is invariant to that scale, so it is not interpretable below this ratio.
MIN_SPREAD_RATIO = 0.01


def load_and_validate_csv(train_csv, test_csv, verbose=True, max_samples=None, seed=42):
    """
    Load and validate CSV files for training.

    Args:
        train_csv (str): Path to training CSV file
        test_csv (str): Path to test CSV file
        verbose (bool): Whether to print detailed information
        max_samples (int, optional): Maximum number of samples to use from train/test sets.
                                     If None, uses all samples. Useful for quick testing.
        seed (int): Random seed for sampling (default: 42)

    Returns:
        dataset: HuggingFace dataset with 'train' and 'test' splits

    Raises:
        FileNotFoundError: If CSV files don't exist
        Exception: If there are issues loading the data
    """
    # Check if files exist
    if not os.path.exists(train_csv):
        # Provide helpful error message with guidance
        error_msg = f"Training data file not found: {train_csv}\n\n"

        # Check if this is for all-tasks scenario (looking for clientN_train_data.csv)
        if "client" in os.path.basename(train_csv) and "_train_data.csv" in train_csv:
            error_msg += "It looks like you're trying to run the all-tasks scenario.\n"
            error_msg += "You need to prepare the data with client splits first.\n\n"
            error_msg += "Run the following command from the examples/advanced/amplify directory:\n\n"
            task_name = os.path.basename(os.path.dirname(train_csv))
            error_msg += f"  python src/combine_data.py --input_dir ./FLAb/data/{task_name} \\\n"
            error_msg += f"      --output_dir ./FLAb/data_fl/{task_name} --num_clients 6 --alpha 1.0\n\n"
            error_msg += "Or prepare all tasks at once:\n\n"
            error_msg += (
                "  for task in aggregation binding expression immunogenicity polyreactivity thermostability; do\n"
            )
            error_msg += "      python src/combine_data.py --input_dir ./FLAb/data/$task \\\n"
            error_msg += "          --output_dir ./FLAb/data_fl/$task --num_clients 6 --alpha 1.0\n"
            error_msg += "  done\n"

        raise FileNotFoundError(error_msg)

    if not os.path.exists(test_csv):
        raise FileNotFoundError(f"Test data file not found: {test_csv}")

    if verbose:
        print(f"Loading dataset from: train={train_csv}, test={test_csv}")
        print(
            f"Data files verified. Train size: {os.path.getsize(train_csv)} bytes, Test size: {os.path.getsize(test_csv)} bytes"
        )

    # Check CSV structure
    if verbose:
        print("Checking CSV file structure...")
        with open(train_csv, "r") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
            print(f"  CSV headers: {headers}")
            first_row = next(reader, None)
            if first_row:
                combined_sample = first_row.get("combined", "N/A")
                if combined_sample and len(combined_sample) > 50:
                    combined_sample = combined_sample[:50] + "..."
                print(f"  First row sample: combined={combined_sample}, fitness={first_row.get('fitness', 'N/A')}")

    # Load dataset (only the columns we need)
    # IMPORTANT: Load fitness as string to avoid PyArrow casting errors with Unicode characters
    data_files = {"train": train_csv, "test": test_csv}
    if verbose:
        print("Loading only 'combined' and 'fitness' columns (fitness loaded as string)...")

    try:
        # Explicitly specify that fitness should be loaded as a string
        # This prevents automatic type inference which fails on Unicode characters
        features = Features(
            {
                "combined": Value("string"),
                "fitness": Value("string"),  # Load as string, we'll clean and cast later
            }
        )
        dataset = load_dataset("csv", data_files=data_files, usecols=["combined", "fitness"], features=features)
        if verbose:
            print(
                f"Dataset loaded successfully. Train samples: {len(dataset['train'])}, Test samples: {len(dataset['test'])}"
            )
    except Exception as e:
        print(f"Error loading dataset: {type(e).__name__}: {e}")
        if verbose:
            import traceback

            print("Full traceback:")
            traceback.print_exc()
        print("Please check that the CSV files exist and are properly formatted")
        raise

    # Check for and filter out invalid values, and convert fitness to float
    for split in ["train", "test"]:
        if dataset[split].features:
            original_size = len(dataset[split])

            # Define a validation and conversion function
            def is_valid_row(x):
                """Check if row has valid combined and fitness values."""
                combined = x.get("combined")
                fitness = x.get("fitness")

                # Check combined field
                if combined is None or combined == "":
                    return False

                # Check fitness field - can be None, empty, or non-numeric string
                if fitness is None or fitness == "":
                    return False

                # Try to convert fitness to float (handles string type)
                # Clean the string by removing all non-printable characters
                try:
                    # Convert to string and strip whitespace
                    fitness_str = str(fitness).strip()
                    # Remove zero-width spaces and other invisible Unicode characters
                    import unicodedata

                    fitness_clean = "".join(
                        c for c in fitness_str if unicodedata.category(c)[0] != "C" or c in "\n\r\t"
                    )
                    # Try to parse as float
                    float(fitness_clean)
                    return True
                except (ValueError, AttributeError):
                    return False

            # Filter invalid rows
            dataset[split] = dataset[split].filter(is_valid_row)

            # Clean fitness values before casting to remove invisible Unicode characters
            def clean_fitness(x):
                """Clean fitness string by removing invisible Unicode characters."""
                import unicodedata

                fitness_str = str(x["fitness"]).strip()
                # Remove control characters (category C) except common whitespace
                fitness_clean = "".join(c for c in fitness_str if unicodedata.category(c)[0] != "C" or c in "\n\r\t")
                x["fitness"] = fitness_clean
                return x

            dataset[split] = dataset[split].map(clean_fitness)

            # Convert fitness column to float type using cast
            new_features = dataset[split].features.copy()
            new_features["fitness"] = Value("float32")
            dataset[split] = dataset[split].cast(new_features)

            filtered_count = original_size - len(dataset[split])
            if filtered_count > 0 and verbose:
                print(f"  WARNING: {split} had {filtered_count} invalid rows (None/empty/non-numeric fitness values)")
                print(f"  Filtered and converted dataset. Remaining samples: {len(dataset[split])}")

    # Optionally sample a random subset for faster testing
    if max_samples is not None:
        for split in ["train", "test"]:
            if len(dataset[split]) > max_samples:
                if verbose:
                    print(
                        f"  Sampling {max_samples} random samples from {split} (originally {len(dataset[split])} samples)"
                    )
                dataset[split] = dataset[split].shuffle(seed=seed).select(range(max_samples))
            elif verbose:
                print(f"  Keeping all {len(dataset[split])} samples from {split} (max_samples={max_samples})")

    return dataset


def _standard_deviation(values):
    """Return 0 for exact constant arrays, nan for empty/non-finite arrays, else np.std."""
    if values.size == 0 or not np.all(np.isfinite(values)):
        return float("nan")
    if np.ptp(values) == 0:
        return 0.0
    return float(np.std(values))


def evaluate_model(model, dataloader_test, loss_fn, device, regressor_idx=None, task_name=None):
    """
    Evaluate model on test data and compute metrics.

    Args:
        model: The model to evaluate
        dataloader_test: DataLoader for test data
        loss_fn: Loss function (e.g., torch.nn.MSELoss())
        device: Device to run evaluation on (CPU or GPU)
        regressor_idx (int, optional): Index of regressor to use for multi-head models. Default: None
        task_name (str, optional): Name of task for logging. Default: None

    Returns:
        dict: Evaluation metrics with keys ``mean_loss``, ``rmse``, ``pearson``,
        ``pred_std``, ``label_std``, ``spread_ratio``, and ``pearson_valid``.
        ``spread_ratio`` is 0 for constant predictions and ``nan`` when the
        label spread is zero or the inputs are non-finite. ``pearson_valid`` is
        ``False`` when the correlation or spread ratio is non-finite, or when
        ``spread_ratio`` is below ``MIN_SPREAD_RATIO``; the raw ``pearson`` value
        is still returned in that case.

    Raises:
        ValueError: If dataloader is empty, indicating a data preparation issue
    """
    with torch.no_grad():
        model.eval()
        test_loss = []
        all_predictions = []
        all_labels = []

        for batch in dataloader_test:
            # Convert to correct dtype and move to GPU
            input_ids = batch["input_ids"].to(torch.long).to(device)
            attention_mask = batch["attention_mask"].to(torch.float32).to(device)
            labels = batch["labels"].to(device)

            # Convert the attention mask to an additive mask
            attention_mask = torch.where(attention_mask == 1, float(0.0), float("-inf"))

            # Forward pass (with or without regressor_idx)
            if regressor_idx is not None:
                output = model(input_ids, attention_mask, regressor_idx=regressor_idx)
            else:
                output = model(input_ids, attention_mask)

            loss = loss_fn(output.squeeze(), labels)
            test_loss.append(loss.item())

            # Store predictions and labels for correlation calculation
            all_predictions.extend(output.squeeze().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        # Check if dataloader was empty
        if len(test_loss) == 0:
            task_info = f" for task '{task_name}'" if task_name else ""
            raise ValueError(
                f"Empty test dataloader{task_info}. "
                f"This indicates a data preparation issue. Please check:\n"
                f"  1. Data files exist and are not empty\n"
                f"  2. Data paths are correct\n"
                f"  3. Data preprocessing is not filtering out all samples"
            )

        mean_test_loss = float(np.mean(test_loss))
        rmse_test_loss = float(np.sqrt(np.mean(test_loss)))

        # Calculate Pearson correlation and prediction/label spread. Pearson's r is
        # invariant to affine rescaling, so a collapsed prediction head with a tiny
        # nonzero spread can still report a large correlation.
        all_predictions = np.asarray(all_predictions)
        all_labels = np.asarray(all_labels)
        pred_std = _standard_deviation(all_predictions)
        label_std = _standard_deviation(all_labels)
        if np.isfinite(pred_std) and np.isfinite(label_std) and label_std > 0:
            spread_ratio = pred_std / label_std
        else:
            spread_ratio = float("nan")
        if np.isfinite(pred_std) and np.isfinite(label_std) and pred_std > 0 and label_std > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                pearson_corr = float(np.corrcoef(all_predictions, all_labels)[0, 1])
        else:
            pearson_corr = float("nan")
        pearson_valid = bool(
            np.isfinite(pearson_corr) and np.isfinite(spread_ratio) and spread_ratio >= MIN_SPREAD_RATIO
        )

        # Print results
        task_prefix = f"Task {task_name} - " if task_name else ""
        validity_note = "" if pearson_valid else " (predictions effectively constant or spread undefined)"
        print(
            f"\n>>> {task_prefix}Test MSE loss: {mean_test_loss:.3f} "
            f"Test RMSE loss: {rmse_test_loss:.3f} Pearson correlation: {pearson_corr:.3f} "
            f"Pred std: {pred_std:.3g} Label std: {label_std:.3g} "
            f"Spread ratio: {spread_ratio:.3g}{validity_note}"
        )

    return {
        "mean_loss": mean_test_loss,
        "rmse": rmse_test_loss,
        "pearson": pearson_corr,
        "pred_std": pred_std,
        "label_std": label_std,
        "spread_ratio": spread_ratio,
        "pearson_valid": pearson_valid,
    }
