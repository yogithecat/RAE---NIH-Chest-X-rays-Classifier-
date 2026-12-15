import constants as c
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd
import matplotlib.pyplot as plt
import os

def load_data():
    """
    Using Pandas DataFrame, load in the CSV data from https://www.kaggle.com/datasets/nih-chest-xrays/data?select=Data_Entry_2017.csv.

    Returns:
        df : The loaded Pandas DataFrame.
    """
    df = pd.read_csv(c.DATA_CSV_PATH)

    # Remove the extra column containing only null values
    df = df.drop(columns='Unnamed: 11', errors='ignore')

    return df


def df_analysis(df: pd.DataFrame):
    """
    Presents a basic overview of a DataFrame.

    Args:
        df : DataFrame to be summarized.
    """
    # Overview of columns, data types and missing values
    print(f'\n{list(df.columns)}')
    df.info()
    print(f'\nNull counts:\n{df.isnull().sum()}')

    # Summarize numerical columns
    num_cols = df.select_dtypes(include='number')
    if not num_cols.empty:
        print(f"\n{df.describe(include='number')}")

    # Summarize categorical columns
    obj_cols = df.select_dtypes(include='object')
    if not obj_cols.empty:
        print(f"\n{df.describe(include='object')}")

    # Get all unique label combinations and their frequency
    with pd.option_context('display.max_rows', None):
        print(f"\nNumber of unique combinations: {df['Finding Labels'].nunique()}\n")
        print(df['Finding Labels'].value_counts().head(10).to_dict())

        # The top ten most common labels (including combinations): 'No Finding': 60361, 'Infiltration': 9547, 'Atelectasis': 4215, 'Effusion': 3955, 'Nodule': 2705, 'Pneumothorax': 2194, 'Mass': 2139, 'Effusion|Infiltration': 1603, 'Atelectasis|Infiltration': 1350, 'Consolidation': 1310


def filter_classes(df: pd.DataFrame):
    """
    Retain images whose individual labels are all
    included in CLASSES_LIST, allowing multiple labels per image.

    Args:
        df : The DataFrame to filter.

    Returns:
        df : The filtered DataFrame.
    """
    to_keep = set(c.CLASSES_LIST)

    # Exclude images containing any label outside the selected classes
    df = df[df['Finding Labels'].apply(
        lambda labels: set(labels.split('|')).issubset(to_keep)
    )].copy()

    return df


def clean_dataframe(df: pd.DataFrame):
    """
    Retain the selected features and clean the DataFrame
    of duplicate entries and null values.

    Args:
        df : The DataFrame to clean.

    Returns:
        df : The cleaned DataFrame.
    """
    num_r1 = df.shape[0]

    # Retain selected features, drop duplicates and drop null values
    df = df[c.FEATURES_TO_USE].copy()
    df = df.drop_duplicates()
    df = df.dropna()

    num_r2 = df.shape[0]

    print(f'\n{num_r1 - num_r2} duplicate and na rows removed')

    return df


def preprocess_image(file_path, label):
    """
    Load, resize and normalize grayscale X-ray images.

    Args:
        file_path : Path to the X-ray image file.
        label : Encoded disease labels associated with the image.

    Returns:
        image : The preprocessed image tensor.
        label : The unchanged encoded disease labels.
    """
    # Accept pathlib.Path / os.PathLike, str, or tf.Tensor
    if not isinstance(file_path, (tf.Tensor, tf.RaggedTensor)):
        file_path = os.fspath(file_path)

    # Read the image and decode it as a single-channel grayscale image
    image = tf.io.read_file(file_path)
    image = tf.io.decode_png(image, channels=1)

    # Normalize pixel values to the range [0, 1]
    image = tf.image.convert_image_dtype(image, tf.float32)

    # Resize the image to the dimensions expected by the model
    image = tf.image.resize(
        image, c.IMAGE_SIZE, antialias=True
    )

    return image, label


def create_dataset(df: pd.DataFrame, file_map: dict,
                   mlb: MultiLabelBinarizer,
                   training: bool = False):
    """
    Create a memory-efficient TensorFlow dataset that loads
    and preprocesses images as they are needed.

    Args:
        df : DataFrame containing image filenames and finding labels.
        file_map : Dictionary mapping image filenames to file paths.
        mlb : MultiLabelBinarizer used to encode disease labels.
        training : Whether the dataset is used for training.

    Returns:
        dataset : The batched and preprocessed TensorFlow dataset.
        labels : Encoded disease labels in the original DataFrame order.
    """
    file_paths = []

    # Locate each image using the filename-to-path mapping
    for idx in df['Image Index']:
        if idx not in file_map:
            raise FileNotFoundError(
                f"Could not find image file: {idx}"
            )

        file_paths.append(str(file_map[idx]))

    # Retain only disease labels predicted by the model.
    # Encode No Finding as an all-zero disease vector.
    labels = [
        [label for label in finding.split('|')
        if label in c.DISEASE_CLASSES]
        for finding in df['Finding Labels']
    ]

    # Convert disease labels into multi-label binary vectors
    labels = mlb.transform(labels).astype(np.float32)

    # Create a dataset containing image paths and encoded labels
    dataset = tf.data.Dataset.from_tensor_slices(
        (file_paths, labels)
    )

    # Shuffle training data before loading images to reduce memory usage.
    # Validation and testing data retain their original order.
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(file_paths),
            seed=c.SEED,
            reshuffle_each_iteration=True
        )

    # Load and preprocess images in parallel
    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Group images into batches and prepare upcoming batches in advance
    dataset = dataset.batch(c.MODEL_BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, labels


def split_by_patient(df: pd.DataFrame):
    """
    Split data into training, validation and testing
    DataFrames without overlapping patients.

    Args:
        df : DataFrame containing images and their associated patient IDs.

    Returns:
        train_df : Training DataFrame.
        val_df : Validation DataFrame.
        test_df : Testing DataFrame.
    """
    # Separate training patients from validation and testing patients
    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=c.TRAIN_SIZE,
        random_state=c.SEED
    )

    train_idx, temp_idx = next(
        splitter.split(df, groups=df['Patient ID'])
    )

    train_df = df.iloc[train_idx]
    temp_df = df.iloc[temp_idx]

    # Split the remaining patients into validation and testing groups
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=c.TEST_SIZE / (c.VAL_SIZE + c.TEST_SIZE),
        random_state=c.SEED
    )

    val_idx, test_idx = next(
        splitter.split(temp_df, groups=temp_df['Patient ID'])
    )

    val_df = temp_df.iloc[val_idx]
    test_df = temp_df.iloc[test_idx]

    # Verify that no patients overlap to prevent data leakage
    train_patients = set(train_df['Patient ID'])
    val_patients = set(val_df['Patient ID'])
    test_patients = set(test_df['Patient ID'])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    return train_df, val_df, test_df


def get_train_test_split(df: pd.DataFrame):
    """
    Prepare streaming training, validation and testing
    datasets using patient-level splitting.

    Args:
        df : DataFrame from which to pull the data.

    Returns:
        train_ds : Training dataset.
        val_ds : Validation dataset.
        test_ds : Testing dataset.
        y_train : Encoded training labels.
        y_val : Encoded validation labels.
        y_test : Encoded testing labels.
    """
    train_df, val_df, test_df = split_by_patient(df)

    # Build a filename-to-path map
    print('\nIndexing image files...')

    file_map = {
        p.name: p
        for p in c.IMAGES_PATH.glob("images_*/images/*")
        if p.is_file()
    }

    print(f'Image files found: {len(file_map)}')

    # Initialize the encoder using only disease classes.
    # Use the same class order across all three datasets.
    mlb = MultiLabelBinarizer(classes=c.DISEASE_CLASSES)
    mlb.fit([[]])

    # Create TensorFlow datasets
    train_ds, y_train = create_dataset(
        train_df, file_map, mlb, training=True
    )

    val_ds, y_val = create_dataset(
        val_df, file_map, mlb
    )

    test_ds, y_test = create_dataset(
        test_df, file_map, mlb
    )

    print(f'\nTraining images: {len(train_df)}')
    print(f'Validation images: {len(val_df)}')
    print(f'Testing images: {len(test_df)}')

    return train_ds, val_ds, test_ds, y_train, y_val, y_test


def calculate_class_weights(y_train: np.ndarray):
    """
    Calculate positive class weights using training labels
    to address multi-label class imbalance.

    Args:
        y_train : Binary encoded training disease labels.

    Returns:
        weights : Positive class weights for each disease.
    """
    # Count positive and negative examples for each disease
    positive_counts = y_train.sum(axis=0)
    negative_counts = len(y_train) - positive_counts

    # Assign larger weights to diseases with fewer positive examples.
    # Use a minimum denominator of 1 to prevent division by zero.
    weights = negative_counts / np.maximum(
        positive_counts, 1
    )

    # Limit weights to prevent excessively large loss contributions
    weights = np.clip(weights, 1.0, 20.0)

    print('\nPositive class weights:')

    for label, weight in zip(c.DISEASE_CLASSES, weights):
        print(f'{label}: {weight:.2f}')

    return weights.astype(np.float32)


def plot_class_combinations(df: pd.DataFrame, top_n: int = 10,
                            filename: str = 'class_combinations.png'):
    """
    Create a pie chart showing the most common label
    combinations and group remaining combinations as Other.

    Args:
        df : DataFrame containing finding labels.
        top_n : Number of most frequent label combinations to display.
        filename : Filename or path used to save the pie chart.
    """
    counts = df['Finding Labels'].value_counts()

    # Separate the most common combinations from the remaining combinations
    top_counts = counts.head(top_n).copy()
    other_count = counts.iloc[top_n:].sum()

    if other_count > 0:
        top_counts.loc['Other'] = other_count

    # Calculate percentages for the chart legend
    percentages = top_counts / top_counts.sum() * 100

    legend_labels = [
        f'{label} ({percentage:.1f}%)'
        for label, percentage in percentages.items()
    ]

    # Create the pie chart without overlapping slice labels
    ax = top_counts.plot.pie(
        figsize=(14, 9),
        labels=[''] * len(top_counts),
        startangle=90,
        ylabel='',
        wedgeprops={'edgecolor': 'white', 'linewidth': 1}
    )

    # Display class names and percentages beside the chart
    ax.legend(
        legend_labels,
        title='Label Combinations',
        loc='center left',
        bbox_to_anchor=(1.02, 0.5),
        fontsize=11,
        frameon=False
    )

    ax.set_title('Distribution of Label Combinations')

    # Save and close the figure
    plt.tight_layout()
    plt.savefig(c.CURRENT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'\nPie chart saved as {filename}')


def plot_class_distribution(df: pd.DataFrame,
                            filename: str = 'class_distribution.png'):
    """
    Plot individual label frequencies, including labels
    appearing in multi-label combinations.

    Args:
        df : DataFrame containing finding labels.
        filename : Filename or path used to save the bar chart.
    """
    # Separate combined labels and count each individual label
    counts = (
        df['Finding Labels']
        .str.split('|')
        .explode()
        .value_counts()
    )

    ax = counts.plot.bar(
        figsize=(12, 6),
        color='steelblue'
    )

    ax.set_title('Individual Class Distribution')
    ax.set_xlabel('Class')
    ax.set_ylabel('Number of Images')
    ax.bar_label(ax.containers[0], fontsize=8)

    # Format, save and close the figure
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(c.CURRENT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'\nBar chart saved as {filename}')