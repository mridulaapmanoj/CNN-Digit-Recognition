"""
MINOR PROJECT: CNN IMAGE CLASSIFICATION AND STREAMLIT APPLICATION
Topic: Handwritten Digit Recognition using MNIST

Run locally:
    pip install streamlit tensorflow numpy matplotlib pillow scikit-learn
    streamlit run StudentName_CNN_Streamlit_Project.py

This single file:
1. Loads the MNIST dataset.
2. Preprocesses images.
3. Builds and trains a CNN.
4. Evaluates the model and displays sample predictions.
5. Provides a Streamlit app for uploading a handwritten digit image.

Note: The model is trained when the app starts and cached for later reruns.
The first launch may take a few minutes. Use a clear, centered, single-digit
image with a dark digit on a light background for best results.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models

# ----------------------------- PAGE SETTINGS -----------------------------

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

CLASS_NAMES = [str(i) for i in range(10)]

# ----------------------------- PART A: CNN -------------------------------

@st.cache_resource(show_spinner="Training the CNN model on MNIST. This may take a few minutes...")
def train_and_evaluate_model():
    """Load MNIST, preprocess it, train a CNN and return evaluation results."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Scale pixel values from 0-255 to 0-1 and add the grayscale channel.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # CNN architecture
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.30),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=0
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    return {
        "model": model,
        "history": history.history,
        "x_test": x_test,
        "y_test": y_test,
        "predictions": predictions,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "train_count": int(x_train.shape[0]),
        "test_count": int(x_test.shape[0])
    }


def prepare_uploaded_image(uploaded_file):
    """
    Convert an uploaded image to a 28x28 grayscale MNIST-like input.
    This basic preprocessing is intended for a centered digit image.
    """
    image = Image.open(uploaded_file).convert("L")
    image = ImageOps.autocontrast(image)

    # MNIST examples normally show a light digit on a dark background.
    # Invert when the image background is predominantly light.
    if np.asarray(image).mean() > 127:
        image = ImageOps.invert(image)

    # Crop around the visible digit and add padding to preserve proportions.
    image_array = np.asarray(image)
    mask = image_array > 30
    if mask.any():
        ys, xs = np.where(mask)
        image = image.crop((int(xs.min()), int(ys.min()),
                            int(xs.max()) + 1, int(ys.max()) + 1))

    image.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28), color=0)
    x_offset = (28 - image.width) // 2
    y_offset = (28 - image.height) // 2
    canvas.paste(image, (x_offset, y_offset))

    processed = np.asarray(canvas).astype("float32") / 255.0
    return processed.reshape(1, 28, 28, 1), canvas


# ----------------------------- PART B: STREAMLIT APP ----------------------

def main():
    st.title("🔢 Handwritten Digit Recognition using CNN")
    st.write(
        "Upload a clear image containing one handwritten digit (0–9). "
        "The trained Convolutional Neural Network will predict the digit."
    )

    with st.spinner("Preparing the MNIST CNN..."):
        result = train_and_evaluate_model()

    model = result["model"]

    tab_predict, tab_results, tab_about = st.tabs(
        ["Digit prediction", "Model results", "About the project"]
    )

    with tab_predict:
        st.subheader("Upload a handwritten digit")
        uploaded_file = st.file_uploader(
            "Choose a PNG, JPG or JPEG image",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_file is not None:
            try:
                processed_input, preview = prepare_uploaded_image(uploaded_file)
                probabilities = model.predict(processed_input, verbose=0)[0]
                predicted_digit = int(np.argmax(probabilities))
                confidence = float(probabilities[predicted_digit]) * 100

                col1, col2 = st.columns(2)
                with col1:
                    st.image(preview, caption="Processed 28 × 28 image", width=180)
                with col2:
                    st.metric("Predicted digit", predicted_digit)
                    st.metric("Model confidence", f"{confidence:.2f}%")

                st.write("Prediction probabilities")
                probability_chart = {
                    "Digit": CLASS_NAMES,
                    "Probability (%)": (probabilities * 100).round(2)
                }
                st.bar_chart(probability_chart, x="Digit", y="Probability (%)")
                st.caption(
                    "Confidence is the model's estimated probability, not a guarantee "
                    "that the prediction is correct."
                )
            except Exception as error:
                st.error(f"Could not process this image. Please try another image. Details: {error}")
        else:
            st.info("Upload one clear, centered handwritten digit to begin.")

    with tab_results:
        st.subheader("Training and testing performance")
        st.write(f"Training images: **{result['train_count']:,}**")
        st.write(f"Testing images: **{result['test_count']:,}**")
        st.metric("Test accuracy", f"{result['test_accuracy'] * 100:.2f}%")
        st.metric("Test loss", f"{result['test_loss']:.4f}")

        history = result["history"]
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history["accuracy"], label="Training accuracy")
        axes[0].plot(history["val_accuracy"], label="Validation accuracy")
        axes[0].set_title("Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history["loss"], label="Training loss")
        axes[1].plot(history["val_loss"], label="Validation loss")
        axes[1].set_title("Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

        st.subheader("Sample actual and predicted labels")
        x_test = result["x_test"]
        y_test = result["y_test"]
        predictions = result["predictions"]
        sample_count = 10
        figure, axes = plt.subplots(2, 5, figsize=(10, 5))
        for index, axis in enumerate(axes.flat):
            axis.imshow(x_test[index].squeeze(), cmap="gray")
            axis.set_title(
                f"Actual: {y_test[index]}\nPredicted: {predictions[index]}",
                color=("green" if y_test[index] == predictions[index] else "red")
            )
            axis.axis("off")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

        st.subheader("Confusion matrix")
        matrix = confusion_matrix(y_test, predictions)
        st.dataframe(matrix, use_container_width=True)

        with st.expander("Classification report"):
            st.text(classification_report(y_test, predictions, digits=4))

        st.subheader("CNN model summary")
        summary_lines = []
        model.summary(print_fn=lambda line: summary_lines.append(line))
        st.code("\n".join(summary_lines))

    with tab_about:
        st.subheader("Project objective")
        st.write(
            "The objective is to classify handwritten digit images from 0 to 9 "
            "using a Convolutional Neural Network and provide a simple interface "
            "for testing an uploaded image."
        )
        st.subheader("Dataset")
        st.write(
            "MNIST contains 70,000 grayscale images of handwritten digits. "
            "There are 60,000 training images and 10,000 test images. "
            "Each image has a size of 28 × 28 pixels and belongs to one of 10 classes."
        )
        st.subheader("Main steps")
        st.markdown(
            "1. Load the MNIST dataset.\n"
            "2. Normalize pixel values and reshape the images.\n"
            "3. Build a CNN using convolution, pooling and dense layers.\n"
            "4. Train the model and validate it.\n"
            "5. Evaluate the model using test data.\n"
            "6. Use Streamlit to accept an image and display the prediction."
        )
        st.subheader("Limitations and future improvements")
        st.write(
            "Predictions may be less accurate for unclear, tilted, very thick, "
            "or poorly centered images. Future work can include better image "
            "preprocessing, data augmentation, more training experiments and "
            "a drawing canvas for entering digits directly."
        )


if __name__ == "__main__":
    main()
