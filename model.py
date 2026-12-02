import numpy as np
import constants as c
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Loss
from tensorflow.keras.metrics import AUC, BinaryAccuracy

from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

from tensorflow.keras.layers import (
    Conv2D, Dense, Dropout, GlobalAveragePooling2D,
    Input, MaxPooling2D, BatchNormalization, Activation,
    RandomRotation, RandomZoom, RandomTranslation
)

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    roc_auc_score,
    precision_score,
    recall_score,
    multilabel_confusion_matrix,
    precision_recall_curve
)



@tf.keras.utils.register_keras_serializable()
class WeightedBinaryCrossentropy(Loss):
    """
    Binary cross-entropy with class-specific positive weights.
    """
    def __init__(self, positive_weights, **kwargs):
        super().__init__(**kwargs)

        self.positive_weights = [
            float(w) for w in positive_weights
        ]

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        weights = tf.constant(
            self.positive_weights, dtype=tf.float32
        )

        epsilon = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred, epsilon, 1.0 - epsilon
        )

        loss = -(
            weights * y_true * tf.math.log(y_pred)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )

        return tf.reduce_mean(loss, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({
            'positive_weights': self.positive_weights
        })
        return config

class Model:
    """
    CNN model built for multi-label classification of chest X-rays.

    Predicts individual labels defined in CLASSES_LIST,
    allowing multiple diseases to be predicted per image.

    Attributes:
        model : Sequential CNN model that is trained.
    """
    def __init__(self, image_size: tuple[int, int] = c.IMAGE_SIZE,
                num_classes=len(c.CLASSES_LIST)) -> None:
        """
        Creates the Sequential model and adds all layers.
        """
        image_shape = (image_size[0], image_size[1], 1)

        model = Sequential([
            Input(shape=image_shape),

            # Data augmentation
            RandomRotation(0.02),
            RandomZoom(0.05),
            RandomTranslation(0.03, 0.03),

            # Convolutional block 1
            Conv2D(32, (3, 3), padding='same', use_bias=False),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),

            # Convolutional block 2
            Conv2D(64, (3, 3), padding='same', use_bias=False),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),

            # Convolutional block 3
            Conv2D(128, (3, 3), padding='same', use_bias=False),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),

            # Convolutional block 4
            Conv2D(256, (3, 3), padding='same', use_bias=False),
            BatchNormalization(),
            Activation('relu'),
            MaxPooling2D(pool_size=(2, 2)),

            GlobalAveragePooling2D(),

            Dense(256, activation='relu'),
            Dropout(0.4),

            Dense(num_classes, activation='sigmoid')
        ])

        model.summary()
        self.model = model

    def train_model(self, train_ds, val_ds,
                    class_weights: np.ndarray):
        """
        Train the model using streaming datasets and
        weighted binary cross-entropy.
        """
        optim = Adam(learning_rate=c.LEARNING_RATE)

        loss_fn = WeightedBinaryCrossentropy(
            positive_weights=class_weights
        )

        self.model.compile(
            loss=loss_fn,
            optimizer=optim,
            metrics=[
                BinaryAccuracy(name='binary_acc'),

                AUC(
                    name='roc_auc',
                    multi_label=True,
                    num_labels=len(c.CLASSES_LIST)
                ),

                AUC(
                    name='pr_auc',
                    curve='PR',
                    multi_label=True,
                    num_labels=len(c.CLASSES_LIST)
                )
            ]
        )

        callbacks = [
            EarlyStopping(
                monitor='val_pr_auc',
                mode='max',
                patience=c.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),

            ReduceLROnPlateau(
                monitor='val_pr_auc',
                mode='max',
                patience=c.LR_PATIENCE,
                factor=c.LR_FACTOR,
                min_lr=c.MIN_LEARNING_RATE,
                verbose=1
            ),

            ModelCheckpoint(
                filepath=str(c.MODEL_SAVE_PATH),
                monitor='val_pr_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        ]

        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=c.MODEL_EPOCHS,
            callbacks=callbacks
        )

        return history


    def optimize_thresholds(self, val_ds, y_val: np.ndarray):
        """
        Find the classification threshold that maximizes
        validation F1 score for each class.
        """
        probs = self.model.predict(val_ds)

        thresholds = np.full(
            len(c.CLASSES_LIST), 0.5, dtype=np.float32
        )

        print('\nOptimized classification thresholds:')

        for i, class_name in enumerate(c.CLASSES_LIST):

            if np.unique(y_val[:, i]).size < 2:
                print(f'{class_name}: 0.5000 (default)')
                continue

            precision, recall, candidates = precision_recall_curve(
                y_val[:, i], probs[:, i]
            )

            f1_scores = (
                2 * precision * recall
                / np.maximum(precision + recall, 1e-8)
            )

            best_idx = np.argmax(f1_scores[:-1])
            thresholds[i] = candidates[best_idx]

            print(
                f'{class_name}: {thresholds[i]:.4f} '
                f'(F1={f1_scores[best_idx]:.4f})'
            )

        return thresholds


    def predict_multilabel(
        self,
        test_ds,
        y_test: np.ndarray,
        threshold=0.5
    ):
        """
        Predict multi-label classifications and evaluate
        overall and per-class performance.
        """
        y_true_bin = y_test.astype(int)

        probs = self.model.predict(test_ds)

        y_pred_bin = (probs >= threshold).astype(int)

        confusion_matrices = multilabel_confusion_matrix(
            y_true_bin, y_pred_bin
        )

        per_class = {}
        roc_scores = []
        ap_scores = []

        for i, class_name in enumerate(c.CLASSES_LIST):
            y_true = y_true_bin[:, i]
            y_pred = y_pred_bin[:, i]
            y_prob = probs[:, i]

            tn, fp, fn, tp = confusion_matrices[i].ravel()

            # ROC AUC requires positive and negative examples
            roc_auc = (
                roc_auc_score(y_true, y_prob)
                if np.unique(y_true).size == 2
                else np.nan
            )

            # Average precision requires positive examples
            avg_precision = (
                average_precision_score(y_true, y_prob)
                if y_true.sum() > 0
                else np.nan
            )

            roc_scores.append(roc_auc)
            ap_scores.append(avg_precision)

            per_class[class_name] = {
                'precision': precision_score(
                    y_true, y_pred, zero_division=0
                ),
                'recall': recall_score(
                    y_true, y_pred, zero_division=0
                ),
                'f1': f1_score(
                    y_true, y_pred, zero_division=0
                ),
                'specificity': tn / (tn + fp) if tn + fp > 0 else np.nan,
                'roc_auc': roc_auc,
                'average_precision': avg_precision,
                'support': int(y_true.sum()),
                'confusion_matrix': confusion_matrices[i].tolist()
            }

        return {
            'exact_match_acc': accuracy_score(
                y_true_bin, y_pred_bin
            ),
            'hamming_loss': hamming_loss(
                y_true_bin, y_pred_bin
            ),
            'macro_f1': f1_score(
                y_true_bin, y_pred_bin, average='macro', zero_division=0
            ),
            'micro_f1': f1_score(
                y_true_bin, y_pred_bin, average='micro', zero_division=0
            ),
            'macro_precision': precision_score(
                y_true_bin, y_pred_bin, average='macro', zero_division=0
            ),
            'macro_recall': recall_score(
                y_true_bin, y_pred_bin, average='macro', zero_division=0
            ),
            'macro_roc_auc': (
                np.nanmean(roc_scores)
                if not np.all(np.isnan(roc_scores))
                else np.nan
            ),
            'macro_average_precision': (
                np.nanmean(ap_scores)
                if not np.all(np.isnan(ap_scores))
                else np.nan
            ),
            'per_class': per_class
        }



    def predict_top_k(self, images: np.ndarray, k: int = 3):
        """
        Return the top k disease candidates and their
        predicted scores for each image.
        """
        probs = self.model.predict(images)

        disease_indices = [
            i for i, label in enumerate(c.CLASSES_LIST)
            if label != 'No Finding'
        ]

        results = []

        for image_probs in probs:
            top_indices = sorted(
                disease_indices,
                key=lambda i: image_probs[i],
                reverse=True
            )[:k]

            predictions = [
                {
                    'disease': c.CLASSES_LIST[i],
                    'score': float(image_probs[i])
                }
                for i in top_indices
            ]

            results.append(predictions)

        return results