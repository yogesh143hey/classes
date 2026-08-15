"""
data_handler.py
---------------

This file handles:

1. Data Import
2. Data Preprocessing
3. Feature Scaling
4. Train/Test Split
5. Model Training

The ModelBuilder class is imported inside
train_model_using_builder() to avoid circular imports.
"""

import pandas as pd


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


class TitanicDataHandler:
    """
    Handles data loading, preprocessing,
    scaling and train/test splitting
    for the Titanic dataset.
    """

    # =========================================================
    # 1. INITIALIZATION
    # =========================================================

    def __init__(
        self,
        url="https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    ):

        self.url = url

        # Original and processed data
        self.raw_data = None
        self.processed_data = None

        # Train/Test data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Scaler
        self.scaler = StandardScaler()

        # Encoders
        self.sex_encoder = LabelEncoder()
        self.embarked_encoder = LabelEncoder()

    # =========================================================
    # 2. DATA IMPORT
    # =========================================================

    def load_data(self):
        """
        Loads Titanic dataset from the given URL.
        """

        print("Loading Titanic dataset...")

        self.raw_data = pd.read_csv(self.url)

        print(
            f"Data loaded: "
            f"{self.raw_data.shape[0]} rows, "
            f"{self.raw_data.shape[1]} columns"
        )

        return self.raw_data

    # =========================================================
    # 3. DATA PREPROCESSING
    # =========================================================

    def preprocess_data(self):
        """
        Performs data preprocessing:

        1. Select useful columns
        2. Handle missing values
        3. Encode categorical columns
        """

        if self.raw_data is None:

            raise ValueError(
                "Call load_data() before preprocess_data()."
            )

        print("Preprocessing data...")

        # Create a copy
        df = self.raw_data.copy()

        # -----------------------------------------------------
        # Select useful columns
        # -----------------------------------------------------

        df = df[
            [
                "Pclass",
                "Sex",
                "Age",
                "SibSp",
                "Parch",
                "Fare",
                "Embarked",
                "Survived"
            ]
        ]

        # -----------------------------------------------------
        # Handle missing Age
        # -----------------------------------------------------

        df["Age"] = df["Age"].fillna(
            df["Age"].median()
        )

        # -----------------------------------------------------
        # Handle missing Embarked
        # -----------------------------------------------------

        df["Embarked"] = df["Embarked"].fillna(
            df["Embarked"].mode()[0]
        )

        # -----------------------------------------------------
        # Encode Sex
        # -----------------------------------------------------

        df["Sex"] = self.sex_encoder.fit_transform(
            df["Sex"]
        )

        # -----------------------------------------------------
        # Encode Embarked
        # -----------------------------------------------------

        df["Embarked"] = self.embarked_encoder.fit_transform(
            df["Embarked"]
        )

        # -----------------------------------------------------
        # Store processed data
        # -----------------------------------------------------

        self.processed_data = df

        print("Preprocessing complete.")

        print("\nProcessed data:")
        print(self.processed_data.head())

        return self.processed_data

    # =========================================================
    # 4. FEATURE SCALING
    # =========================================================

    def scale_features(self):
        """
        Standardizes numerical features.

        Formula:

            z = (x - mean) / standard deviation

        Scaling is useful for:
            - Perceptron
            - MLP
            - Neural Networks
        """

        if self.processed_data is None:

            raise ValueError(
                "Call preprocess_data() before scale_features()."
            )

        print("\nScaling features...")

        # Separate features and target
        X = self.processed_data.drop(
            "Survived",
            axis=1
        )

        y = self.processed_data["Survived"]

        # Fit scaler and transform features
        X_scaled = self.scaler.fit_transform(X)

        # Convert back to DataFrame
        X_scaled = pd.DataFrame(
            X_scaled,
            columns=X.columns,
            index=X.index
        )

        # Add target column
        X_scaled["Survived"] = y

        # Update processed data
        self.processed_data = X_scaled

        print("Feature scaling complete.")

        return self.processed_data

    # =========================================================
    # 5. TRAIN / TEST SPLIT
    # =========================================================

    def split_data(
        self,
        test_size=0.2,
        random_state=42
    ):
        """
        Splits processed data into training and testing data.
        """

        if self.processed_data is None:

            raise ValueError(
                "Call preprocess_data() before split_data()."
            )

        print("\nSplitting data...")

        # -----------------------------------------------------
        # Input features
        # -----------------------------------------------------

        X = self.processed_data.drop(
            "Survived",
            axis=1
        )

        # -----------------------------------------------------
        # Target
        # -----------------------------------------------------

        y = self.processed_data["Survived"]

        # -----------------------------------------------------
        # Train/Test Split
        # -----------------------------------------------------

        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        print(
            f"Data split: "
            f"{len(self.X_train)} train rows, "
            f"{len(self.X_test)} test rows"
        )

        return (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        )

    # =========================================================
    # 6. COMPLETE PREPARATION
    # =========================================================

    def prepare_data(
        self,
        test_size=0.2,
        random_state=42
    ):
        """
        Runs the complete data preparation pipeline:

            Load
              ↓
            Preprocess
              ↓
            Scale
              ↓
            Split
        """

        self.load_data()

        self.preprocess_data()

        self.scale_features()

        return self.split_data(
            test_size=test_size,
            random_state=random_state
        )

    # =========================================================
    # 7. TRAIN MODEL USING MODEL BUILDER
    # =========================================================

    def train_model_using_builder(
        self,
        model_type="mlp"
    ):
        """
        Uses ModelBuilder to train a model.

        Supported models:

            "decision_tree"
            "perceptron"
            "mlp"
        """

        # -----------------------------------------------------
        # Deferred import
        # -----------------------------------------------------

        from model_builder import ModelBuilder

        # -----------------------------------------------------
        # Check whether data has been split
        # -----------------------------------------------------

        if self.X_train is None:

            raise ValueError(
                "Call split_data() or prepare_data() "
                "before train_model_using_builder()."
            )

        # -----------------------------------------------------
        # Create ModelBuilder
        # -----------------------------------------------------

        builder = ModelBuilder()

        # =====================================================
        # DECISION TREE
        # =====================================================

        if model_type == "decision_tree":

            model = builder.build_decision_tree()

            model = builder.train_model(
                self.X_train,
                self.y_train
            )

        # =====================================================
        # PERCEPTRON
        # =====================================================

        elif model_type == "perceptron":

            model = builder.build_and_train_perceptron(
                self.X_train,
                self.y_train
            )

        # =====================================================
        # MLP
        # =====================================================

        elif model_type == "mlp":

            model = builder.build_and_train_mlp(
                self.X_train,
                self.y_train,
                hidden_layer_sizes=(16, 8),
                activation="relu"
            )

        # =====================================================
        # INVALID MODEL
        # =====================================================

        else:

            raise ValueError(
                "Invalid model_type. Choose from: "
                "'decision_tree', "
                "'perceptron', "
                "'mlp'"
            )

        # -----------------------------------------------------
        # Evaluate model
        # -----------------------------------------------------

        accuracy = builder.evaluate(
            model,
            self.X_test,
            self.y_test
        )

        # -----------------------------------------------------
        # Calculate loss
        # -----------------------------------------------------

        losses = builder.calculate_loss(
            self.X_test,
            self.y_test
        )

        return model, accuracy, losses


# =============================================================
# MAIN PROGRAM
# =============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TITANIC MACHINE LEARNING PROJECT")
    print("=" * 60)

    # ---------------------------------------------------------
    # Create Data Handler
    # ---------------------------------------------------------

    handler = TitanicDataHandler()

    # ---------------------------------------------------------
    # Prepare Data
    # ---------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = handler.prepare_data()

    # ---------------------------------------------------------
    # Display shapes
    # ---------------------------------------------------------

    print("\nData shapes:")

    print(
        "X_train:",
        X_train.shape
    )

    print(
        "X_test:",
        X_test.shape
    )

    print(
        "y_train:",
        y_train.shape
    )

    print(
        "y_test:",
        y_test.shape
    )

    # =========================================================
    # PERCEPTRON
    # =========================================================

    print("\n")
    print("=" * 60)
    print("TRAINING PERCEPTRON")
    print("=" * 60)

    perceptron_model, perceptron_accuracy, perceptron_losses = (
        handler.train_model_using_builder(
            model_type="perceptron"
        )
    )

    # =========================================================
    # MLP
    # =========================================================

    print("\n")
    print("=" * 60)
    print("TRAINING MLP")
    print("=" * 60)

    mlp_model, mlp_accuracy, mlp_losses = (
        handler.train_model_using_builder(
            model_type="mlp"
        )
    )

    # =========================================================
    # FINAL COMPARISON
    # =========================================================

    print("\n")
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        f"Perceptron Accuracy : "
        f"{perceptron_accuracy:.2%}"
    )

    print(
        f"MLP Accuracy        : "
        f"{mlp_accuracy:.2%}"
    )

    print("\nProject completed.")