import utilities as u
from model import Model
import constants as c
import pandas as pd
import matplotlib.pyplot as plt
from pprint import pprint
from tensorflow.keras.utils import set_random_seed


def plot_training_history(history):
    """
    Plot training and validation performance
    across all completed epochs.

    Args:
        history : History object containing training and validation metrics.
    """
    # Metrics to visualize and their corresponding plot titles
    metrics = {
        'loss': 'Weighted Binary Cross-Entropy Loss',
        'binary_acc': 'Binary Accuracy',
        'roc_auc': 'ROC AUC',
        'pr_auc': 'PR AUC'
    }

    # Determine the number of completed training epochs
    epochs = range(1, len(history.history['loss']) + 1)

    # Create a separate plot for each metric
    for metric, title in metrics.items():

        plt.figure(figsize=(10, 6))

        plt.plot(
            epochs,
            history.history[metric],
            label='Training'
        )

        plt.plot(
            epochs,
            history.history[f'val_{metric}'],
            label='Validation'
        )

        plt.title(title)
        plt.xlabel('Epoch')
        plt.ylabel(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        # Save each plot to the results directory
        plt.savefig(
            c.RESULTS_DIR / f'training_{metric}.png',
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()


def main():
    """
    Execute the complete chest X-ray classification pipeline,
    including data preparation, baseline evaluation, model training,
    threshold optimization and testing.

    Save evaluation metrics, training history, classification
    thresholds and visualizations to the results directory.
    """

    # Set the random seed for reproducibility
    set_random_seed(c.SEED)

    # Load and clean the full dataset
    df = u.load_data()
    df = u.clean_dataframe(df)

    # Visualize class distributions before filtering
    u.plot_class_combinations(
        df,
        filename=c.RESULTS_DIR / 'full_class_combinations.png'
    )

    u.plot_class_distribution(
        df,
        filename=c.RESULTS_DIR / 'full_class_distribution.png'
    )

    # Retain images containing only the selected classes
    df_filt = u.filter_classes(df)
    u.df_analysis(df_filt)

    print(f'\nTotal dataset images: {len(df)}')
    print(f'Eligible dataset images: {len(df_filt)}')
    print(f'Excluded images: {len(df) - len(df_filt)}')

    # Visualize class distributions after filtering
    u.plot_class_combinations(
        df_filt,
        filename=c.RESULTS_DIR / 'filtered_class_combinations.png'
    )

    u.plot_class_distribution(
        df_filt,
        filename=c.RESULTS_DIR / 'filtered_class_distribution.png'
    )

    # Initialize the custom CNN model
    model = Model()

    # Create streaming TensorFlow datasets using patient-level splitting
    train_ds, val_ds, test_ds, y_train, y_val, y_test = (
        u.get_train_test_split(df_filt)
    )

    # Derive No Finding for class distribution reporting.
    # The original four-class labels are retained for model training.
    y_train_full = model.add_no_finding(y_train)
    y_val_full = model.add_no_finding(y_val)
    y_test_full = model.add_no_finding(y_test)

    print('\nClass distribution:')

    # Report the number of positive examples for each evaluation class
    for i, label in enumerate(c.CLASSES_LIST):
        print(
            f'{label}: '
            f'Train={int(y_train_full[:, i].sum())}, '
            f'Validation={int(y_val_full[:, i].sum())}, '
            f'Test={int(y_test_full[:, i].sum())}'
        )

    # Evaluate an always-No-Finding baseline on the same testing dataset.
    # This baseline does not require training or image features.
    baseline_metrics = model.evaluate_baseline(y_test)

    print('\nBaseline evaluation metrics:')
    pprint(baseline_metrics, sort_dicts=False)

    # Save overall and per-class baseline evaluation results
    with open(c.RESULTS_DIR / "baseline_metrics.txt", "w") as f:
        pprint(baseline_metrics, stream=f, sort_dicts=False)

    pd.DataFrame(baseline_metrics['per_class']).T.to_csv(
        c.RESULTS_DIR / "baseline_per_class_metrics.csv"
    )

    # Calculate positive class weights using only training labels
    # to address class imbalance without using validation or testing data.
    class_weights = u.calculate_class_weights(y_train)

    # Train the custom CNN using training and validation datasets
    history = model.train_model(
        train_ds, val_ds, class_weights
    )

    # Convert training history into a DataFrame
    history_df = pd.DataFrame(history.history)

    # Start epoch numbering at 1 instead of 0
    history_df.index = history_df.index + 1
    history_df.index.name = 'Epoch'

    # Save training history and generate performance plots
    history_df.to_csv(
        c.RESULTS_DIR / "training_history.csv"
    )

    plot_training_history(history)

    # Optimize individual disease thresholds using validation F1 scores.
    # Testing data is not used during threshold optimization.
    thresholds = model.optimize_thresholds(val_ds, y_val)

    # Save optimized disease thresholds for future predictions
    threshold_df = pd.DataFrame({
        'Class': c.DISEASE_CLASSES,
        'Threshold': thresholds
    })

    threshold_df.to_csv(
        c.RESULTS_DIR / "classification_thresholds.csv",
        index=False
    )

    # Evaluate the trained model on the testing dataset
    # using the optimized classification thresholds.
    metrics = model.predict_multilabel(
        test_ds, y_test, threshold=thresholds
    )

    print('\nTest evaluation metrics:')
    pprint(metrics, sort_dicts=False)

    # Save test evaluation results
    with open(c.RESULTS_DIR / "test_metrics.txt", "w") as f:
        pprint(metrics, stream=f, sort_dicts=False)

    # Save individual class metrics
    pd.DataFrame(metrics['per_class']).T.to_csv(
        c.RESULTS_DIR / "per_class_metrics.csv"
    )

    # Compare overall baseline and trained CNN performance.
    # Per-class metrics are excluded because they are saved separately.
    comparison_df = pd.DataFrame({
        'Baseline': {
            k: v for k, v in baseline_metrics.items()
            if k != 'per_class'
        },
        'Custom CNN': {
            k: v for k, v in metrics.items()
            if k != 'per_class'
        }
    })

    comparison_df.index.name = 'Metric'

    print('\nModel comparison:')
    print(comparison_df.round(4))

    comparison_df.to_csv(
        c.RESULTS_DIR / "model_comparison.csv"
    )

    # Retrieve the first five example images from the testing dataset
    example_images, example_labels = next(iter(test_ds))

    example_images = example_images[:5]
    example_labels = example_labels[:5].numpy()

    # Include No Finding in the actual labels for reporting
    example_labels = model.add_no_finding(example_labels)

    # Predict all four disease classes using their individual thresholds
    predictions = model.predict_findings(
        example_images, thresholds
    )

    print('\nExample predictions:')

    for i, prediction in enumerate(predictions):

        # Convert binary encoded labels back into readable class names
        actual_labels = [
            label
            for j, label in enumerate(c.CLASSES_LIST)
            if example_labels[i, j] == 1
        ]

        print(f'\nTest image {i + 1}')
        print(f"Actual labels: {' | '.join(actual_labels)}")

        # No Finding is predicted only when all four diseases are absent
        no_finding = (
            'Yes' if prediction['no_finding'] else 'No'
        )

        print(f'Predicted No Finding: {no_finding}')

        # Display every disease's classification, sigmoid score and threshold.
        # Sigmoid scores should not be interpreted as calibrated probabilities.
        for disease in prediction['diseases']:

            status = (
                'Present' if disease['present'] else 'Absent'
            )

            print(
                f"{disease['disease']}: {status} | "
                f"Score: {disease['score']:.4f} | "
                f"Threshold: {disease['threshold']:.4f}"
            )



if __name__ == '__main__':
    main()