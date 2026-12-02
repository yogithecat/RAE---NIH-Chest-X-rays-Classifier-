import constants as c
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd
import matplotlib.pyplot as plt


def load_data():
    """
    Using Pandas DataFrame, load in the CSV data from https://www.kaggle.com/datasets/nih-chest-xrays/data?select=Data_Entry_2017.csv.

    Returns:
        df : The loaded Pandas DataFrame.
    """
    df = pd.read_csv(c.DATA_CSV_PATH)
    # There is an error in the reading where a column "Unnamed: 11" appears. Needs to be removed because all values are null
    df = df.drop(columns='Unnamed: 11', errors='ignore')

    return df

def df_analysis(df: pd.DataFrame):
    """
    Presents a basic overview of a dataframe.

    Args:
        df : Dataframe to be summarized.
    """
    # overview
    print(f'\n{list(df.columns)}')
    df.info()
    print(f'\nNull counts:\n{df.isnull().sum()}')

    num_cols = df.select_dtypes(include='number')
    if not num_cols.empty:
        print(f"\n{df.describe(include='number')}")

    obj_cols = df.select_dtypes(include='object')
    if not obj_cols.empty:
        print(f"\n{df.describe(include='object')}")

    # get all unique disease combinations and their frequency
    with pd.option_context('display.max_rows', None):
        print(f"\nNumber of unique combinations: {df['Finding Labels'].nunique()}\n")
        print(df['Finding Labels'].value_counts().head(10).to_dict())
        # The top ten most common labels (including combinations): 'No Finding': 60361, 'Infiltration': 9547, 'Atelectasis': 4215, 'Effusion': 3955, 'Nodule': 2705, 'Pneumothorax': 2194, 'Mass': 2139, 'Effusion|Infiltration': 1603, 'Atelectasis|Infiltration': 1350, 'Consolidation': 1310

def filter_classes(df: pd.DataFrame):
    """
    Retain images whose individual disease labels are all
    included in CLASSES_LIST, allowing multiple labels per image.

    Args:
        df : The DataFrame to filter.

    Returns:
        df : The filtered DataFrame.
    """
    to_keep = set(c.CLASSES_LIST)

    df = df[df['Finding Labels'].apply(
        lambda labels: set(labels.split('|')).issubset(to_keep)
    )].copy()

    return df


def clean_dataframe(df: pd.DataFrame):
    """
    Clean the DataFrame of duplicate entries and null values

    Args:
        df : The DataFrame to clean.

    Returns:
        df : The cleaned DataFrame.
    """
    # drop duplicates, drop nulls
    num_r1 = df.shape[0]

    df = df[c.FEATURES_TO_USE].copy()
    df = df.drop_duplicates()
    df = df.dropna()

    num_r2 =  df.shape[0]

    print(f'\n{num_r1 - num_r2} duplicate and na rows removed')

    return df

# Load and preprocess X-ray images
def preprocess_image(file_path, label):
    """
    Load, resize and normalize grayscale X-ray images.
    """
    image = tf.io.read_file(file_path)
    image = tf.io.decode_png(image, channels=1)

    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(
        image, c.IMAGE_SIZE, antialias=True
    )

    return image, label


def create_dataset(df: pd.DataFrame, file_map: dict,
                   mlb: MultiLabelBinarizer,
                   training: bool = False):
    """
    Create a memory-efficient TensorFlow dataset.
    """
    file_paths = []

    for idx in df['Image Index']:
        if idx not in file_map:
            raise FileNotFoundError(
                f"Could not find image file: {idx}"
            )

        file_paths.append(str(file_map[idx]))

    labels = df['Finding Labels'].str.split('|').tolist()
    labels = mlb.transform(labels).astype(np.float32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (file_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(file_paths),
            seed=c.SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(c.MODEL_BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, labels


# split by patient to prevent data leakage
def split_by_patient(df: pd.DataFrame):
    """
    Split data into training, validation and testing
    datasets without overlapping patients.
    """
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

    # Verify that no patients overlap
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

    # Initialize multi-label encoder
    mlb = MultiLabelBinarizer(classes=c.CLASSES_LIST)
    mlb.fit(train_df['Finding Labels'].str.split('|'))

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
    """
    positive_counts = y_train.sum(axis=0)
    negative_counts = len(y_train) - positive_counts

    weights = negative_counts / np.maximum(
        positive_counts, 1
    )

    weights = np.clip(weights, 1.0, 20.0)

    print('\nPositive class weights:')

    for label, weight in zip(c.CLASSES_LIST, weights):
        print(f'{label}: {weight:.2f}')

    return weights.astype(np.float32)






def plot_class_combinations(df: pd.DataFrame, top_n: int = 10,
                            filename: str = 'class_combinations.png'):
    """
    Create a pie chart showing the most common label
    combinations and group remaining combinations as Other.
    """
    counts = df['Finding Labels'].value_counts()

    top_counts = counts.head(top_n).copy()
    other_count = counts.iloc[top_n:].sum()

    if other_count > 0:
        top_counts.loc['Other'] = other_count

    ax = top_counts.plot.pie(
        figsize=(12, 9),
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.8,
        ylabel=''
    )

    ax.set_title('Distribution of Label Combinations')

    plt.tight_layout()
    plt.savefig(c.CURRENT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'\nPie chart saved as {filename}')



def plot_class_distribution(df: pd.DataFrame,
                            filename: str = 'class_distribution.png'):
    """
    Plot individual label frequencies, including labels
    appearing in multi-label combinations.
    """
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

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(c.CURRENT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'\nBar chart saved as {filename}')