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
    """
    metrics = {
        'loss': 'Weighted Binary Cross-Entropy Loss',
        'binary_acc': 'Binary Accuracy',
        'roc_auc': 'ROC AUC',
        'pr_auc': 'PR AUC'
    }

    epochs = range(1, len(history.history['loss']) + 1)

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

        plt.savefig(
            c.CURRENT_DIR / f'training_{metric}.png',
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()

def main():

    set_random_seed(c.SEED) # for reproducibility


    # Load full dataset
    df = u.load_data()
    df = u.clean_dataframe(df)

    # Visualize full dataset
    u.plot_class_combinations(
        df, filename='full_class_combinations.png'
    )

    u.plot_class_distribution(
        df, filename='full_class_distribution.png'
    )

    # Limit data to first 4999 entries from folder images_001
    # df = df.head(4999)

    df_filt = u.filter_classes(df)
    u.df_analysis(df_filt)

    print(f'\nTotal dataset images: {len(df)}')
    print(f'Eligible dataset images: {len(df_filt)}')
    print(f'Excluded images: {len(df) - len(df_filt)}')


    u.plot_class_combinations(
        df_filt, filename='filtered_class_combinations.png'
    )

    u.plot_class_distribution(
        df_filt, filename='filtered_class_distribution.png'
    )

    model = Model()

    # Create streaming TensorFlow datasets
    train_ds, val_ds, test_ds, y_train, y_val, y_test = (
        u.get_train_test_split(df_filt)
    )

    print('\nClass distribution:')

    for i, label in enumerate(c.CLASSES_LIST):
        print(
            f'{label}: '
            f'Train={int(y_train[:, i].sum())}, '
            f'Validation={int(y_val[:, i].sum())}, '
            f'Test={int(y_test[:, i].sum())}'
        )

    # Calculate positive class weights from training data
    class_weights = u.calculate_class_weights(y_train)


    # Train the improved CNN
    history = model.train_model(
        train_ds, val_ds, class_weights
    )


    # Save training history
    history_df = pd.DataFrame(history.history)

    history_df.index = history_df.index + 1
    history_df.index.name = 'Epoch'

    history_df.to_csv(
        c.CURRENT_DIR / "training_history.csv"
    )

    plot_training_history(history)


    # Optimize classification thresholds using validation data
    thresholds = model.optimize_thresholds(val_ds, y_val)

    # Save thresholds alongside the trained model
    threshold_df = pd.DataFrame({
        'Class': c.CLASSES_LIST,
        'Threshold': thresholds
    })

    threshold_df.to_csv(
        c.CURRENT_DIR / "classification_thresholds.csv",
        index=False
    )


    # Evaluate on the testing dataset
    metrics = model.predict_multilabel(
        test_ds, y_test, threshold=thresholds
    )

    print('\nTest evaluation metrics:')
    pprint(metrics, sort_dicts=False)


    # Save test evaluation results
    with open(c.CURRENT_DIR / "test_metrics.txt", "w") as f:
        pprint(metrics, stream=f, sort_dicts=False)

    # Save individual class metrics
    pd.DataFrame(metrics['per_class']).T.to_csv(
        c.CURRENT_DIR / "per_class_metrics.csv"
    )


    # Retrieve five example images from the testing dataset
    example_images, example_labels = next(iter(test_ds))

    example_images = example_images[:5]
    example_labels = example_labels[:5].numpy()

    # Display top three disease candidates
    predictions = model.predict_top_k(
        example_images, k=3
    )

    print('\nExample predictions:')

    for i, prediction in enumerate(predictions):

        actual_labels = [
            label
            for j, label in enumerate(c.CLASSES_LIST)
            if example_labels[i, j] == 1
        ]

        print(f'\nTest image {i + 1}')
        print(f"Actual labels: {' | '.join(actual_labels)}")

        for disease in prediction:
            print(
                f"{disease['disease']}: "
                f"{disease['score']:.2%}"
            )


if __name__ == '__main__':
    main()
