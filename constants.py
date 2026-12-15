from pathlib import Path
CURRENT_DIR = Path(__file__).resolve().parent # current directory

RESULTS_DIR = CURRENT_DIR / "results_v2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ROOT_DIR = CURRENT_DIR.parent # one level up from the current directory

IMAGES_PATH = CURRENT_DIR / "data" / "images" # the "images" folder contains subfolders "images_001", _002, _003, etc.
IMAGES_DEMO_PATH = CURRENT_DIR / "demo_data"

DATA_CSV_PATH = CURRENT_DIR / "data" / "Data_Entry_2017.csv"

MODEL_SAVE_PATH = CURRENT_DIR / "best_model_v2.keras"

# All individual classes, no combinations
ALL_IND_CLASSES_LIST = ['No Finding', 'Atelectasis', 'Consolidation', 'Infiltration', 'Pneumothorax', 'Edema', 'Emphysema', 'Fibrosis', 'Effusion', 'Pneumonia', 'Pleural_Thickening', 'Cardiomegaly', 'Nodule', 'Mass', 'Hernia']

# Subset of the possible individual classes. For experimenting purposes
CLASSES_LIST = ['No Finding', 'Infiltration', 'Atelectasis', 'Effusion', 'Nodule']
CLASS_THRESHOLDS_PATH = CURRENT_DIR / "results_v2" / "classification_thresholds.csv"

# Disease classes directly predicted by the model 
DISEASE_CLASSES = [ 'Infiltration', 'Atelectasis', 'Effusion', 'Nodule' ]


# retain Patient ID for patient-level splitting to prevent data leakage.
FEATURES_TO_USE = ['Image Index', 'Finding Labels', 'View Position', 'Patient ID']

# changed to 224x224
IMAGE_SIZE = (224, 224)

SEED = 42 # input for any random_state parameters. For consistency purposes 

MODEL_BATCH_SIZE = 32
MODEL_EPOCHS = 30
LEARNING_RATE = 0.001


# Training callbacks
EARLY_STOPPING_PATIENCE = 5
LR_PATIENCE = 2
LR_FACTOR = 0.5
MIN_LEARNING_RATE = 0.000001

# Data split proportions
TRAIN_SIZE = 0.80
VAL_SIZE = 0.10
TEST_SIZE = 0.10