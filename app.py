import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ------------------ Load model and columns ------------------
with open("random_forest_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("model_columns.pkl", "rb") as file:
    model_columns = pickle.load(file)

# ------------------ Page configuration ------------------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ Theme + Effects ------------------
st.markdown(
    """
    <style>
    /* Main page gradient */
    .stApp {
        background: linear-gradient(135deg, #EDE7F6, #BA68C8, #F8BBD0);
        color: black !important;
        transition: background 1s ease;
    }

    /* Sidebar gradient */
    .stSidebar {
        background: linear-gradient(180deg, #D1C4E9, #7B1FA2, #B39DDB);
        color: black !important;
        transition: background 1s ease;
    }

    /* Glitter headings with dark purple */
    @keyframes glitter {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    h1, h2, h3 {
        background: linear-gradient(270deg, #4B0082, #6A0DAD, #8A2BE2);
        background-size: 400% 400%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: glitter 3s ease infinite;
        transition: transform 0.3s ease, text-shadow 0.3s ease;
    }
    h1:hover, h2:hover, h3:hover {
        transform: scale(1.05);
        text-shadow: 0 0 10px #4B0082, 0 0 20px #6A0DAD;
    }

    /* Predict button gradient and hover */
    .stButton > button {
        background: linear-gradient(135deg, #7B1FA2, #BA68C8);
        color: black !important;
        border-radius: 12px;
        border: none;
        padding: 10px 22px;
        font-weight: bold;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
        transition: all 0.4s ease-in-out;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #EC407A, #E91E63, #C2185B);
        color: white !important;
        transform: scale(1.1) rotate(-1deg);
        box-shadow: 0px 0px 20px rgba(255, 64, 129, 0.8), 
                    0px 0px 40px rgba(186, 104, 200, 0.8);
    }

    /* Input boxes effect */
    .stTextInput > div > div > input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] {
        background: rgba(255, 255, 255, 0.6);
        color: black !important;
        border: 2px solid transparent;
        border-radius: 12px;
        padding: 8px;
        backdrop-filter: blur(6px);
        transition: all 0.4s ease-in-out;
    }
    .stTextInput > div > div > input:hover,
    .stNumberInput input:hover,
    .stSelectbox div[data-baseweb="select"]:hover {
        border: 2px solid #EC407A;
        box-shadow: 0 0 15px rgba(236, 64, 122, 0.7), 
                    0 0 25px rgba(186, 104, 200, 0.6);
        transform: scale(1.03);
    }
    .stTextInput > div > div > input:focus,
    .stNumberInput input:focus,
    .stSelectbox div[data-baseweb="select"]:focus {
        border: 2px solid #7B1FA2;
        box-shadow: 0 0 20px rgba(123, 31, 162, 0.7), 
                    0 0 30px rgba(234, 76, 137, 0.6);
    }

    /* Label colors and hover */
    .stNumberInput label, .stSelectbox label {
        color: #4B0082 !important;  
        font-weight: bold;
        transition: all 0.3s ease-in-out;
    }
    .stNumberInput label:hover, .stSelectbox label:hover {
        color: #EC407A !important;
        text-shadow: 0 0 5px #BA68C8;
    }

    /* Card / container glassmorphism */
    .block-container {
        background: rgba(255, 255, 255, 0.4);
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(12px);
        transition: all 0.4s ease-in-out;
    }
    .block-container:hover {
        transform: scale(1.01);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------ Sidebar navigation ------------------
page = st.sidebar.selectbox("Navigation", ["Prediction", "Feature Insights", "About"])
st.sidebar.markdown("")

# ------------------ Page 1: Prediction ------------------
if page == "Prediction":
    st.title("Heart Disease Prediction")
    st.subheader("Enter patient details to predict Heart Disease status")

    col1, col2, col3 = st.columns(3)

    with col1:
        Age = st.number_input("Age", 1, 120, 50, help="Patient age in years")
        Sex = st.selectbox("Sex", ["Male", "Female"], help="Biological sex")
        ChestPainType = st.selectbox("ChestPainType", ["TA", "ATA", "NAP", "ASY"],
                                     help="Chest pain type: TA=Typical Angina, ATA=Atypical, NAP=Non-Anginal, ASY=No pain")
        RestingBP = st.number_input("RestingBP", 50, 250, 120, help="Resting blood pressure in mmHg")

    with col2:
        Cholesterol = st.number_input("Cholesterol", 100, 600, 200, help="Serum cholesterol in mg/dL")
        FastingBS = st.selectbox("FastingBS", [0, 1], help="Fasting blood sugar > 120 mg/dL? 0=No, 1=Yes")
        RestingECG = st.selectbox("RestingECG", ["Normal", "ST", "TWaveAbnormality"],
                                  help="Resting ECG: Normal=No issue, ST=ST segment issue, TWaveAbnormality=T wave issue")
        MaxHR = st.number_input("MaxHR", 60, 220, 150, help="Maximum heart rate achieved during exercise")

    with col3:
        ExerciseAngina = st.selectbox("ExerciseAngina", ["Yes", "No"], help="Exercise-induced chest pain?")
        Oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, 0.1,
                                  help="ST depression during exercise relative to rest. Higher = heart stress")
        ST_Slope = st.selectbox("ST_Slope", ["Up", "Flat", "Down"],
                                help="Slope of ST segment during exercise: Up=Normal, Flat=Mild issue, Down=Severe issue")

    # Prepare input
    input_data = pd.DataFrame({
        "Age": [Age],
        "RestingBP": [RestingBP],
        "Cholesterol": [Cholesterol],
        "FastingBS": [FastingBS],
        "MaxHR": [MaxHR],
        "Oldpeak": [Oldpeak],
        "Sex": [Sex],
        "ChestPainType": [ChestPainType],
        "RestingECG": [RestingECG],
        "ExerciseAngina": [ExerciseAngina],
        "ST_Slope": [ST_Slope]
    })

    input_data = pd.get_dummies(input_data)
    for col in model_columns:
        if col not in input_data.columns:
            input_data[col] = 0
    input_data = input_data[model_columns]

    if st.button("Predict"):
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.markdown("<h2 style='color:#4B0082;'>Prediction: Heart Disease Present</h2>", unsafe_allow_html=True)
        else:
            st.markdown("<h2 style='color:#4B0082;'>Prediction: Heart Disease Not Present</h2>", unsafe_allow_html=True)

# ------------------ Page 2: Feature Insights ------------------
elif page == "Feature Insights":
    st.title("📊 Feature Importance & Data Insights")

    importance = model.feature_importances_
    feature_names = model_columns
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importance}).sort_values(by="Importance", ascending=False)

    st.subheader("🔹 Feature Importance")
    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation='h',
        color="Importance",
        color_continuous_scale='Plasma',
        hover_data={"Importance": ":.4f"},
        title="Feature Importance (Random Forest)"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔹 Feature Correlation Heatmap (Sample Data)")
    try:
        df = pd.read_csv("heart.csv")
        corr = df.corr()
        fig2, ax2 = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap="plasma", ax=ax2)
        st.pyplot(fig2)
    except:
        st.info("Place 'heart.csv' in the project folder to show correlation heatmap.")

# ------------------ Page 3: About ------------------
else:
    st.title("ℹ️ About Heart Disease Predictor")
