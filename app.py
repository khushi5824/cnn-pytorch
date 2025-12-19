import streamlit as st
import os
from auth import create_users_table, add_user, authenticate
from model import predict
from PIL import Image

st.set_page_config(page_title="Intern Streamlit App")

UPLOAD_DIR = "assets/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

create_users_table()

# Session State
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ---------------- LOGIN PAGE ----------------
def login_page():
    st.title("🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Login"):
            if authenticate(username, password):
                st.session_state.logged_in = True
                st.success("Login Successful")
                st.rerun()
            else:
                st.error("Invalid Username or Password")

    with col2:
        if st.button("Register"):
            if add_user(username, password):
                st.success("User Registered Successfully")
            else:
                st.warning("Username already exists. Please login.")

# ---------------- HOME PAGE ----------------
def home_page():
    st.title("🏠 Home")
    st.write("Welcome to the Streamlit Prediction Interface")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

# ---------------- UPLOAD & PREDICTION ----------------
def upload_predict_page():
    st.title("📤 Upload & Prediction")

    uploaded_file = st.file_uploader(
        "Upload Image or Video",
        type=["jpg", "png", "jpeg", "mp4", "avi"]
    )

    if uploaded_file is not None:
        file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success("File uploaded successfully")

        # Display Image (FIXED PART)
        if uploaded_file.type.startswith("image"):
            img = Image.open(uploaded_file)
            st.image(img, width=150)

        if st.button("Run Prediction"):
            with st.spinner("Running prediction..."):
                result = predict(file_path)

            st.subheader("🔍 Prediction Result")
            st.write(f"**Class:** {result['label']}")
            st.write(f"**Confidence:** {result['confidence'] * 100}%")

# ---------------- MAIN ROUTING ----------------
if not st.session_state.logged_in:
    login_page()
else:
    menu = st.sidebar.selectbox(
        "Navigation",
        ["Home", "Upload & Prediction"]
    )

    if menu == "Home":
        home_page()
    elif menu == "Upload & Prediction":
        upload_predict_page()
