from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

from data_handler import TitanicDataHandler

from activation_functions import ActivationFunctions
from loss_functions import LossFunctions
import numpy as np

class ModelBuilder:
    """
    Builds, trains and evaluates machine learning models.

    Supported models:
        1. Decision Tree
        2. Perceptron
        3. MLP
    """

    def __init__(
        self,
        max_depth=4,
        random_state=42
    ):

        self.max_depth = max_depth
        self.random_state = random_state

        self.model = None
        self.model_type = None

    # =========================================================
    # 1. DECISION TREE
    # =========================================================

    def build_decision_tree(self):
        """
        Creates a Decision Tree classifier.
        """

        print("Building Decision Tree...")

        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            random_state=self.random_state
        )

        self.model_type = "Decision Tree"

        return self.model

    # =========================================================
    # 2. PERCEPTRON
    # =========================================================

    def build_perceptron(self):
        """
        Creates a Perceptron classifier.
        """

        print("Building Perceptron...")

        self.model = Perceptron(
            max_iter=1000,
            tol=1e-3,
            random_state=self.random_state
        )

        self.model_type = "Perceptron"

        return self.model

    # =========================================================
    # 3. MLP
    # =========================================================

    def build_mlp(
        self,
        hidden_layer_sizes=(16, 8),
        activation="relu"
    ):
        """
        Creates a Multi-Layer Perceptron classifier.

        hidden_layer_sizes:
            Number of neurons in hidden layers.

        activation:
            Activation function used by hidden layers.
        """

        print("Building MLP...")

        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            max_iter=500,
            random_state=self.random_state
        )

        self.model_type = "MLP"

        return self.model

    # =========================================================
    # 4. TRAIN MODEL
    # =========================================================

    def train_model(
        self,
        X_train,
        y_train
    ):
        """
        Trains the selected model.
        """

        if self.model is None:
            raise ValueError(
                "Build a model before training."
            )

        print(
            f"Training {self.model_type}..."
        )

        self.model.fit(
            X_train,
            y_train
        )

        print("Model training complete.")

        return self.model

    # =========================================================
    # 5. PREDICTION
    # =========================================================

    def predict(self, X_test):
        """
        Generates predictions.
        """

        if self.model is None:
            raise ValueError(
                "Train a model before prediction."
            )

        return self.model.predict(X_test)

    # =========================================================
    # 6. PROBABILITY PREDICTION
    # =========================================================

    def predict_probability(self, X_test):
        """
        Returns probability predictions.

        Useful for calculating
        Binary Cross Entropy.
        """

        if self.model is None:
            raise ValueError(
                "Train a model before prediction."
            )

        if not hasattr(self.model, "predict_proba"):
            raise ValueError(
                "This model does not support predict_proba()."
            )

        return self.model.predict_proba(X_test)[:, 1]

    # =========================================================
    # 7. EVALUATION
    # =========================================================

    def evaluate(
        self,
        model,
        X_test,
        y_test
    ):
        """
        Evaluates model using accuracy.
        """

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        print(
            f"{self.model_type} Accuracy: "
            f"{accuracy:.2%}"
        )

        return accuracy

    # =========================================================
    # 8. LOSS CALCULATION
    # =========================================================

    def calculate_loss(
        self,
        X_test,
        y_test
    ):
        """
        Calculates MSE and Binary Cross Entropy.
        """

        predictions = self.predict(X_test)

        # MSE using class predictions
        mse_loss = LossFunctions.mse(
            y_test,
            predictions
        )

        print(
            f"MSE Loss: {mse_loss:.4f}"
        )

        # Binary Cross Entropy
        try:

            probabilities = self.predict_probability(
                X_test
            )

            bce_loss = LossFunctions.binary_cross_entropy(
                y_test,
                probabilities
            )

            print(
                f"Binary Cross Entropy: "
                f"{bce_loss:.4f}"
            )

            return mse_loss, bce_loss

        except ValueError:

            print(
                "Binary Cross Entropy could not "
                "be calculated for this model."
            )

            return mse_loss, None

    # =========================================================
    # 9. BUILD AND TRAIN PERCEPTRON
    # =========================================================

    def build_and_train_perceptron(
        self,
        X_train,
        y_train
    ):
        """
        Builds and trains a Perceptron.
        """

        self.build_perceptron()

        return self.train_model(
            X_train,
            y_train
        )

    # =========================================================
    # 10. BUILD AND TRAIN MLP
    # =========================================================

    def build_and_train_mlp(
        self,
        X_train,
        y_train,
        hidden_layer_sizes=(16, 8),
        activation="relu"
    ):
        """
        Builds and trains an MLP.
        """

        self.build_mlp(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation
        )

        return self.train_model(
            X_train,
            y_train
        )

    # =========================================================
    # 11. ORIGINAL METHOD
    # =========================================================

    def build_and_train(
        self,
        X_train,
        y_train
    ):
        """
        Original method maintained for compatibility
        with data_handler.py.

        By default, it builds a Decision Tree.
        """

        self.build_decision_tree()

        return self.train_model(
            X_train,
            y_train
        )


# =============================================================
# MAIN PROGRAM
# =============================================================

if __name__ == "__main__":

    print(
        "=== Running model_builder.py directly ==="
    )

    # ---------------------------------------------------------
    # 1. Load and prepare data
    # ---------------------------------------------------------

    handler = TitanicDataHandler()

    handler.load_data()

    handler.preprocess_data()

    X_train, X_test, y_train, y_test = (
        handler.split_data()
    )

    # =========================================================
    # 2. PERCEPTRON
    # =========================================================

    print("\n")
    print("=" * 50)
    print("PERCEPTRON")
    print("=" * 50)

    perceptron_builder = ModelBuilder()

    perceptron_model = (
        perceptron_builder.build_and_train_perceptron(
            X_train,
            y_train
        )
    )

    perceptron_builder.evaluate(
        perceptron_model,
        X_test,
        y_test
    )

    perceptron_builder.calculate_loss(
        X_test,
        y_test
    )

    # =========================================================
    # 3. MLP
    # =========================================================

    print("\n")
    print("=" * 50)
    print("MLP")
    print("=" * 50)

    mlp_builder = ModelBuilder()

    mlp_model = (
        mlp_builder.build_and_train_mlp(
            X_train,
            y_train,
            hidden_layer_sizes=(16, 8),
            activation="relu"
        )
    )

    mlp_builder.evaluate(
        mlp_model,
        X_test,
        y_test
    )

    mlp_builder.calculate_loss(
        X_test,
        y_test
    )

    # =========================================================
    # 4. TEST ACTIVATION FUNCTIONS
    # =========================================================

    print("\n")
    print("=" * 50)
    print("ACTIVATION FUNCTIONS")
    print("=" * 50)

    values = np.array(
        [-2, -1, 0, 1, 2]
    )

    print(
        "Input:",
        values
    )

    print(
        "Step:",
        ActivationFunctions.step(values)
    )

    print(
        "Sigmoid:",
        ActivationFunctions.sigmoid(values)
    )

    print(
        "ReLU:",
        ActivationFunctions.relu(values)
    )

    # =========================================================
    # 5. TEST LOSS FUNCTIONS
    # =========================================================

    print("\n")
    print("=" * 50)
    print("LOSS FUNCTIONS")
    print("=" * 50)

    y_true = np.array(
        [1, 0, 1, 1]
    )

    y_pred = np.array(
        [0.9, 0.2, 0.8, 0.7]
    )

    print(
        "Actual:",
        y_true
    )

    print(
        "Predicted:",
        y_pred
    )

    print(
        "MSE:",
        LossFunctions.mse(
            y_true,
            y_pred
        )
    )

    print(
        "Binary Cross Entropy:",
        LossFunctions.binary_cross_entropy(
            y_true,
            y_pred
        )
    )