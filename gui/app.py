from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st
import numpy as np
import cv2
from skimage.feature import hog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from part_c_text.preprocessing.text_cleaning import clean_arabic_text

from part_a_numerical.preprocessing.preprocessing import (
    load_data,
    clean_data
)

st.set_page_config(
    page_title="Machine Learning Project",
    layout="centered"
)

st.title("Machine Learning Project")
st.write("Welcome to our Machine Learning application!")

st.divider()

df = load_data()

model_choice = st.selectbox(
    "Choose your model:",
    [
        "Numerical Prediction",
        "Image Classification",
        "Text Classification"
    ]
)

st.divider()

if model_choice == "Numerical Prediction":

    st.header("Car Price Prediction")
    st.write("Enter the car information below:")

    manufacturers = sorted(df["Manufacturer"].dropna().unique())
    categories = sorted(df["Category"].dropna().unique())
    fuel_types = sorted(df["Fuel type"].dropna().unique())
    gearbox_types = sorted(df["Gear box type"].dropna().unique())
    drive_wheels = sorted(df["Drive wheels"].dropna().unique())
    doors_options = sorted(df["Doors"].dropna().unique())
    wheel_options = sorted(df["Wheel"].dropna().unique())
    colors = sorted(df["Color"].dropna().unique())

    with st.form("car_information"):

        st.subheader("Basic Information")

        col1, col2 = st.columns(2)

        with col1:
            manufacturer = st.selectbox(
                "Manufacturer",
                manufacturers
            )

            car_model = st.text_input(
                "Car Model",
                value="RX 450"
            )

            year = st.number_input(
                "Production Year",
                min_value=int(df["Prod. year"].min()),
                max_value=int(df["Prod. year"].max()),
                value=2018
            )

            category = st.selectbox(
                "Category",
                categories
            )

        with col2:
            engine = st.number_input(
                "Engine Volume",
                min_value=0.5,
                max_value=8.0,
                value=2.0,
                step=0.1
            )

            turbo = st.checkbox("Turbo")

            mileage = st.number_input(
                "Mileage (km)",
                min_value=0,
                max_value=1_000_000,
                value=100000
            )

            cylinders = st.number_input(
                "Cylinders",
                min_value=1,
                max_value=16,
                value=4
            )

        st.divider()
        st.subheader("Additional Information")

        col3, col4 = st.columns(2)

        with col3:

            levy_unknown = st.checkbox("Levy is unknown")

            levy = st.number_input(
                "Levy",
                min_value=0,
                max_value=10000,
                value=700,
                disabled=levy_unknown
            )

            leather = st.selectbox(
                "Leather Interior",
                ["Yes", "No"]
            )

            fuel = st.selectbox(
                "Fuel Type",
                fuel_types
            )

            gearbox = st.selectbox(
                "Gear Box Type",
                gearbox_types
            )

        with col4:

            drive = st.selectbox(
                "Drive Wheels",
                drive_wheels
            )

            doors = st.selectbox(
                "Doors",
                doors_options,
                format_func=lambda x: {
                    "02-Mar": "2-3",
                    "04-May": "4-5",
                    ">5": "More than 5"
                }.get(x, x)
            )

            wheel = st.selectbox(
                "Wheel",
                wheel_options
            )

            color = st.selectbox(
                "Color",
                colors
            )

            airbags = st.number_input(
                "Airbags",
                min_value=0,
                max_value=16,
                value=4
            )

        predict_button = st.form_submit_button(
            "Predict Price"
        )

    if predict_button:

        if not car_model.strip():
            st.warning("Please enter the car model.")

        else:

            engine_value = str(engine)

            if turbo:
                engine_value += " Turbo"

            input_data = pd.DataFrame([{
                "Levy": "-" if levy_unknown else str(levy),
                "Manufacturer": manufacturer,
                "Model": car_model.strip(),
                "Prod. year": year,
                "Category": category,
                "Leather interior": leather,
                "Fuel type": fuel,
                "Engine volume": engine_value,
                "Mileage": f"{mileage} km",
                "Cylinders": float(cylinders),
                "Gear box type": gearbox,
                "Drive wheels": drive,
                "Doors": doors,
                "Wheel": wheel,
                "Color": color,
                "Airbags": airbags
            }])

            processed_input = clean_data(input_data)

            st.divider()
            st.subheader("Prediction Results")

            knn_path = ROOT / "models/knn/knn_model.pkl"
            knn_prep_path = ROOT / "models/knn/knn_preprocessor.pkl"

            if knn_path.exists() and knn_prep_path.exists():

                knn_model = joblib.load(knn_path)
                knn_preprocessor = joblib.load(knn_prep_path)

                knn_input = knn_preprocessor.transform(
                    processed_input
                )

                knn_prediction = knn_model.predict(
                    knn_input
                )[0]

                st.metric(
                    "KNN Predicted Price",
                    f"{max(0, knn_prediction):,.2f}"
                )

            else:
                st.info(
                    "KNN model files are not available yet. "
                    "Please make sure KNN model files are available."
                )



elif model_choice == "Image Classification":

    st.header("Flower Classification")

    st.write(
        "Upload a flower image and the model "
        "will predict its class."
    )

    uploaded_image = st.file_uploader(
        "Choose a flower image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption="Uploaded Image",
            use_container_width=True
        )

        image_model_path = (
            ROOT / "models/images/flower_classifier.joblib"
        )

        if image_model_path.exists():

            try:

                bundle = joblib.load(image_model_path)

                model = bundle["model"]
                label_encoder = bundle["label_encoder"]
                img_size = bundle["img_size"]
                hog_params = bundle["hog_params"]

                file_bytes = np.frombuffer(
                    uploaded_image.getvalue(),
                    np.uint8
                )

                img = cv2.imdecode(
                    file_bytes,
                    cv2.IMREAD_COLOR
                )

                if img is None:

                    st.error("Could not read this image.")

                else:

                    img_rgb = cv2.cvtColor(
                        img,
                        cv2.COLOR_BGR2RGB
                    )

                    resized = cv2.resize(
                        img_rgb,
                        tuple(img_size)
                    )

                    resized = resized.astype(
                        np.float32
                    ) / 255

                    features = hog(
                        resized,
                        orientations=hog_params["orientations"],
                        pixels_per_cell=tuple(
                            hog_params["pixels_per_cell"]
                        ),
                        cells_per_block=tuple(
                            hog_params["cells_per_block"]
                        ),
                        visualize=False,
                        channel_axis=-1
                    )

                    prediction = model.predict(
                        features.reshape(1, -1)
                    )

                    predicted_class = (
                        label_encoder.inverse_transform(
                            prediction
                        )[0]
                    )

                    st.divider()

                    st.subheader("Classification Result")

                    st.success(
                        f"Predicted Flower: {predicted_class.title()}"
                    )

            except Exception as e:

                st.error(f"Prediction Error: {e}")

        else:

            st.info(
                "Image model is not available yet. "
                "Please save the trained model first."
            )


elif model_choice == "Text Classification":

    st.header("Arabic News Classification")

    st.write(
        "Enter an Arabic news article and the model "
        "will predict its category."
    )

    user_text = st.text_area(
        "Enter your Arabic news article:",
        height=250,
        placeholder="Enter The Text"
    )

    if st.button("Classify News"):

        if not user_text.strip():

            st.warning("Please enter some text first.")

        elif len(user_text.split()) < 5:

            st.warning(
                "The text is too short. "
                "Please enter a longer news article."
            )

        else:

            model_path = ROOT / "models/text/arabic_news_pipeline.pkl"

            if model_path.exists():

                try:

                    bundle = joblib.load(model_path)

                    text_model = bundle["model"]
                    rejection_threshold = bundle["rejection_threshold"]

                    cleaned_text = clean_arabic_text(user_text)

                    if not cleaned_text.strip():

                        st.warning(
                            "The entered text is empty after cleaning."
                        )

                    else:

                        prediction = text_model.predict(
                            [cleaned_text]
                        )[0]

                        scores = text_model.decision_function([cleaned_text])[0]

                        top_two_scores = np.sort(scores)[-2:]
                        margin = top_two_scores[-1] - top_two_scores[-2]

                        st.divider()
                        st.subheader("Classification Result")

                        if margin < rejection_threshold:

                            st.warning(
                                "Unable to classify this text reliably. "
                                "Please provide a clearer or more detailed article."
                            )

                        else:

                            st.success(
                                f"Predicted Category: {prediction}"
                            )

                except Exception as e:

                    st.error(f"Prediction Error: {e}")

            else:

                st.error(
                    "Text model not found! "
                    "Please train and save the text model first."
                )