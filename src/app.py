import streamlit as st

from predict import load_label_encoders, predict_rating

def main():
    """
    Create a Streamlit web app for predicting restaurant dining ratings.
    """
    # Configure the page layout and browser tab information
    st.set_page_config(
        page_title="Restaurant Rating Prediction",
        page_icon="🍽️",
        layout="centered",
    )

    # Display the main title and short description
    st.title("🍽️ Restaurant Rating Prediction")
    st.write(
        "This app predicts a restaurant's dining rating using a trained Machine Learning model."
    )

    # Try to load the saved label encoders
    try:
        label_encoders = load_label_encoders()
    except Exception as error:
        # Show a friendly error if the model files are missing or cannot be loaded
        st.error(f"Unable to load saved label encoders: {error}")
        st.stop()

    # Create a dropdown for restaurant category using the saved encoder classes
    category_options = [str(value) for value in label_encoders["Category"].classes_]
    selected_category = st.selectbox("Category", category_options)

    # Create a dropdown for locality using the saved encoder classes
    locality_options = [str(value) for value in label_encoders["Locality"].classes_]
    selected_locality = st.selectbox("Locality", locality_options)

    # Create numeric input fields for the model features
    pricing_for_2 = st.number_input(
        "Pricing for 2",
        min_value=100,
        value=1000,
        step=10,
    )

    dining_review_count = st.number_input(
        "Dining Review Count",
        min_value=0,
        value=100,
        step=1,
    )

    delivery_rating = st.number_input(
        "Delivery Rating",
        min_value=0.0,
        max_value=5.0,
        value=4.0,
        step=0.1,
    )

    delivery_rating_count = st.number_input(
        "Delivery Rating Count",
        min_value=0,
        value=50,
        step=1,
    )

    # Add a button to trigger prediction
    if st.button("Predict Rating"):
        try:
            # Call the prediction function with the user's selected inputs
            prediction = predict_rating(
                category=selected_category,
                pricing_for_2=float(pricing_for_2),
                locality=selected_locality,
                dining_review_count=float(dining_review_count),
                delivery_rating=float(delivery_rating),
                delivery_rating_count=float(delivery_rating_count),
            )

            # Display the final prediction in a success message
            st.success(f"Predicted Dining Rating: {prediction:.2f}")
        except Exception as error:
            # Show a clear error message if prediction fails
            st.error(f"Prediction failed: {error}")

    # Add a simple footer at the bottom of the page
    st.markdown("---")
    st.caption("Developed using Streamlit and Scikit-learn")


if __name__ == "__main__":
    main()