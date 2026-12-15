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

    Increases the loss contribution of positive examples for
    underrepresented diseases.
    """
    def __init__(self, positive_weights, **kwargs):
        """
        Initialize the weighted binary cross-entropy loss.

        Args:
            positive_weights : Positive loss weights for each disease.
            **kwargs : Additional Keras loss configuration parameters.
        """
        super().__init__(**kwargs)

        self.positive_weights = [
            float(w) for w in positive_weights
        ]

    def call(self, y_true, y_pred):
        """
        Calculate weighted binary cross-entropy for each image.

        Args:
            y_true : Binary encoded disease labels.
            y_pred : Predicted sigmoid scores for each disease.

        Returns:
            loss : Mean loss across disease classes for each image.
        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        weights = tf.constant(
            self.positive_weights, dtype=tf.float32
        )

        # Clip scores to avoid taking the logarithm of zero.
        epsilon = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred, epsilon, 1.0 - epsilon
        )

        # Apply class weights only to the positive term of binary cross-entropy.
        loss = -(
            weights * y_true * tf.math.log(y_pred)
            + (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        )

        # Average the loss across diseases for each image.
        return tf.reduce_mean(loss, axis=-1)

    def get_config(self):
        """
        Return the loss configuration for model serialization.

        Returns:
            config : Dictionary containing the loss configuration and positive weights.
        """
        config = super().get_config()
        config.update({
            'positive_weights': self.positive_weights
        })
        return config

class Model:
    """
    CNN model built for multi-label classification of chest X-rays.

    Predicts individual disease labels defined in DISEASE_CLASSES,
    allowing multiple diseases to be predicted per image. No Finding
    is derived when none of the selected diseases are predicted.

    Attributes:
        model : Sequential CNN model that is trained.
    """
    def __init__(self, image_size: tuple[int, int] = c.IMAGE_SIZE,
                num_classes=len(c.DISEASE_CLASSES)) -> None:
        """
        Creates the Sequential model and adds all layers.

        Args:
            image_size : Height and width of the input grayscale images.
            num_classes : Number of disease classes predicted by the model.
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

            # Reduce each feature map to a single value.
            GlobalAveragePooling2D(),

            # Classification head with dropout to reduce overfitting.
            Dense(256, activation='relu'),
            Dropout(0.4),

            # Independent sigmoid scores allow multiple diseases per image.
            Dense(num_classes, activation='sigmoid')
        ])

        model.summary()
        self.model = model

    @classmethod
    def from_keras_file(cls, filepath, image_size=c.IMAGE_SIZE,
                        num_classes=len(c.DISEASE_CLASSES)):
        instance = cls(image_size=image_size, num_classes=num_classes)
        instance.model.load_weights(filepath)
        return instance

    def train_model(self, train_ds, val_ds,
                    class_weights: np.ndarray):
        """
        Train the model using streaming datasets and
        weighted binary cross-entropy.

        Args:
            train_ds : Training dataset.
            val_ds : Validation dataset.
            class_weights : Positive loss weights for each disease.

        Returns:
            history : Keras History object containing training and validation metrics.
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
                    num_labels=len(c.DISEASE_CLASSES)
                ),

                AUC(
                    name='pr_auc',
                    curve='PR',
                    multi_label=True,
                    num_labels=len(c.DISEASE_CLASSES)
                )
            ]
        )

        # Monitor validation PR AUC to select the best model.
        callbacks = [
            EarlyStopping(
                monitor='val_pr_auc',
                mode='max',
                patience=c.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),

            # Reduce the learning rate when validation PR AUC stops improving.
            ReduceLROnPlateau(
                monitor='val_pr_auc',
                mode='max',
                patience=c.LR_PATIENCE,
                factor=c.LR_FACTOR,
                min_lr=c.MIN_LEARNING_RATE,
                verbose=1
            ),

            # Save the model with the highest validation PR AUC.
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
        validation F1 score for each disease.

        Args:
            val_ds : Validation dataset.
            y_val : Encoded validation labels in dataset order.

        Returns:
            thresholds : Optimized classification thresholds for each disease.
        """
        # Use validation predictions rather than test predictions to select thresholds.
        probs = self.model.predict(val_ds)

        thresholds = np.full(
            len(c.DISEASE_CLASSES), 0.5, dtype=np.float32
        )

        print('\nOptimized classification thresholds:')

        for i, class_name in enumerate(c.DISEASE_CLASSES):

            # Retain the default threshold if either label value is missing.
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

            # The final precision-recall point has no corresponding threshold.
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
        Predict disease labels and derive No Finding before
        evaluating the model on the testing dataset.

        Args:
            test_ds : Testing dataset.
            y_test : Encoded testing labels in dataset order.
            threshold : Classification threshold or array of disease thresholds.

        Returns:
            metrics : Dictionary containing overall and per-class evaluation metrics.
        """
        disease_probs = self.model.predict(test_ds)
        # Convert sigmoid scores into binary disease predictions.
        disease_preds = (disease_probs >= threshold).astype(int)

        # Derive No Finding for actual and predicted labels
        y_true_bin = self.add_no_finding(y_test.astype(int))
        y_pred_bin = self.add_no_finding(disease_preds)

        # Derive a heuristic No Finding ranking score for ROC AUC and average precision.
        # This is not a calibrated probability or the threshold-based No Finding decision.
        no_finding_score = 1.0 - np.max(
            disease_probs, axis=1, keepdims=True
        )

        probs = np.concatenate(
            (no_finding_score, disease_probs), axis=1
        )

        return self.evaluate_predictions(
            y_true_bin, y_pred_bin, probs
        )


    def add_no_finding(self, disease_labels: np.ndarray):
        """
        Derive No Finding when all four disease labels are negative.

        Args:
            disease_labels : Two-dimensional array of binary disease labels.

        Returns:
            labels : Binary labels with No Finding prepended as the first column.
        """
        no_finding = (
            disease_labels.sum(axis=1, keepdims=True) == 0
        ).astype(int)

        return np.concatenate(
            (no_finding, disease_labels), axis=1
        )


    def evaluate_predictions(self, y_true_bin, y_pred_bin, probs):
        """
        Evaluate overall and per-class performance
        using all five evaluation classes.

        Args:
            y_true_bin : Actual binary labels for all evaluation classes.
            y_pred_bin : Predicted binary labels for all evaluation classes.
            probs : Prediction scores used for ROC AUC and average precision.

        Returns:
            metrics : Dictionary containing overall metrics and per-class results.
        """
        # Calculate a separate binary confusion matrix for each evaluation class.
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
                'specificity': (
                    tn / (tn + fp)
                    if tn + fp > 0 else np.nan
                ),
                'roc_auc': roc_auc,
                'average_precision': avg_precision,
                'support': int(y_true.sum()),
                'confusion_matrix': confusion_matrices[i].tolist()
            }

        # Aggregate metrics across all five evaluation classes.
        return {
            'exact_match_acc': accuracy_score(
                y_true_bin, y_pred_bin
            ),
            'hamming_loss': hamming_loss(
                y_true_bin, y_pred_bin
            ),
            'macro_f1': f1_score(
                y_true_bin, y_pred_bin,
                average='macro', zero_division=0
            ),
            'micro_f1': f1_score(
                y_true_bin, y_pred_bin,
                average='micro', zero_division=0
            ),
            'macro_precision': precision_score(
                y_true_bin, y_pred_bin,
                average='macro', zero_division=0
            ),
            'macro_recall': recall_score(
                y_true_bin, y_pred_bin,
                average='macro', zero_division=0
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


    def predict_findings(self, images, thresholds):
        """
        Return prediction scores and classifications for
        every disease, with No Finding derived separately.

        Args:
            images : Batch of preprocessed X-ray images.
            thresholds : Classification threshold for each disease.

        Returns:
            results : List of dictionaries containing No Finding status and
                      each disease score, threshold and classification.
        """
        # Sigmoid scores are not calibrated probabilities.
        probs = self.model.predict(images)

        results = []

        # Report every disease score and its threshold-based classification.
        for image_probs in probs:
            disease_preds = image_probs >= thresholds

            predictions = [
                {
                    'disease': class_name,
                    'score': float(image_probs[i]),
                    'threshold': float(thresholds[i]),
                    'present': bool(disease_preds[i])
                }
                for i, class_name in enumerate(c.DISEASE_CLASSES)
            ]

            results.append({
                'no_finding': not bool(np.any(disease_preds)),
                'diseases': predictions
            })

        return results


    def evaluate_baseline(self, y_test: np.ndarray):
        """
        Evaluate a baseline that always predicts No Finding
        without training a model or using image features.

        Args:
            y_test : Encoded testing disease labels.

        Returns:
            metrics : Dictionary containing overall and per-class baseline metrics.
        """
        y_true_bin = self.add_no_finding(y_test.astype(int))

        # Predict No Finding for every image and no positive disease labels.
        baseline_preds = np.zeros_like(y_true_bin)
        baseline_preds[:, 0] = 1

        # Use constant scores for the baseline ranking metrics.
        baseline_probs = baseline_preds.astype(np.float32)

        return self.evaluate_predictions(
            y_true_bin,
            baseline_preds,
            baseline_probs
        )
