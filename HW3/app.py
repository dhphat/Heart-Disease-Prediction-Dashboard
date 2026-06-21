# Streamlit deployment link: https://share.streamlit.io/... (Please paste your deployment URL here)

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Page Configuration & SEO
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI
st.markdown("""
<style>
    .chart-badge {
        background-color: #2D2D2D;
        color: white;
        padding: 6px 16px;
        border-radius: 6px 6px 0 0;
        font-weight: 600;
        font-size: 0.95rem;
        display: inline-block;
        border: 2px solid #333333;
        border-bottom: none;
        margin-bottom: -6px;
    }
</style>
""", unsafe_allow_html=True)

# Load Data and Train Models
@st.cache_resource
def load_data_and_train():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, "raw_train.csv")
    val_path = os.path.join(base_dir, "raw_val.csv")
    test_path = os.path.join(base_dir, "raw_test.csv")
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']
    X_val = val_df.drop('target', axis=1)
    y_val = val_df['target']
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']
    
    # 8 Classification models
    models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_leaf=2),
        'k-NN': KNeighborsClassifier(n_neighbors=7),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'AdaBoost': AdaBoostClassifier(random_state=42, n_estimators=50),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss', max_depth=3)
    }
    
    trained_models = {}
    val_accuracies = {}
    test_accuracies = {}
    
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        trained_models[name] = clf
        val_accuracies[name] = accuracy_score(y_val, clf.predict(X_val))
        test_accuracies[name] = accuracy_score(y_test, clf.predict(X_test))
        
    # Ensemble (Soft Voting)
    ensemble = VotingClassifier(
        estimators=[(name, clf) for name, clf in trained_models.items()],
        voting='soft'
    )
    ensemble.fit(X_train, y_train)
    trained_models['Ensemble (Soft Voting)'] = ensemble
    val_accuracies['Ensemble (Soft Voting)'] = accuracy_score(y_val, ensemble.predict(X_val))
    test_accuracies['Ensemble (Soft Voting)'] = accuracy_score(y_test, ensemble.predict(X_test))
    
    return trained_models, val_accuracies, test_accuracies, X_train.columns

trained_models, val_accuracies, test_accuracies, feature_cols = load_data_and_train()

# Define Scaling Parameters (derived from UCI Cleveland)
MEANS = {
    'age': 58.5,
    'trestbps': 135.0,
    'chol': 240.8,
    'thalach': 148.0,
    'oldpeak': 1.0
}
STDS = {
    'age': 8.98,
    'trestbps': 17.59,
    'chol': 52.74,
    'thalach': 22.64,
    'oldpeak': 1.121
}

# Pre-defined patients for quick select
EXAMPLES = {
    "Manual Input": None,
    "Example 1 (No Heart Disease)": {
        'age': 58, 'sex': 1, 'cp': 2, 'trestbps': 130, 'chol': 250, 'fbs': 0,
        'restecg': 1, 'thalach': 150, 'exang': 0, 'oldpeak': 1.0, 'slope': 1, 'ca': 0, 'thal': 3
    },
    "Example 2 (Heart Disease)": {
        'age': 62, 'sex': 1, 'cp': 4, 'trestbps': 132, 'chol': 207, 'fbs': 0,
        'restecg': 1, 'thalach': 129, 'exang': 1, 'oldpeak': 2.2, 'slope': 2, 'ca': 3, 'thal': 7
    }
}

# Header
st.markdown("# :red[Web App Demo]")

# Layout division
left_col, right_col = st.columns([1.0, 1.3])

# Callback for example selection changes
def on_patient_change():
    pat = st.session_state.selected_patient
    if pat != "Manual Input" and EXAMPLES[pat] is not None:
        st.session_state.features = EXAMPLES[pat].copy()

# Initialize session state for features if not present
if 'features' not in st.session_state:
    st.session_state.features = {
        'age': 58.0, 'sex': 1, 'cp': 2, 'trestbps': 130.0, 'chol': 250.0, 'fbs': 0,
        'restecg': 1, 'thalach': 150.0, 'exang': 0, 'oldpeak': 1.0, 'slope': 1, 'ca': 0, 'thal': 3
    }

with left_col:
    st.subheader("✍️ Enter Patient Features")
    
    # Input fields organized in a 4-column layout
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        age = st.number_input("age (years)", min_value=1, max_value=120, value=int(st.session_state.features['age']), step=1)
        chol = st.number_input("chol (serum cholesterol mg/dl)", min_value=50, max_value=600, value=int(st.session_state.features['chol']), step=1)
        exang = st.selectbox("exang (exercise angina 1/0)", options=[0, 1], index=[0, 1].index(int(st.session_state.features['exang'])))
        
    with col2:
        sex = st.selectbox("sex (0=female, 1=male)", options=[0, 1], index=[0, 1].index(int(st.session_state.features['sex'])))
        fbs = st.selectbox("fbs (>120 mg/dl? 1/0)", options=[0, 1], index=[0, 1].index(int(st.session_state.features['fbs'])))
        oldpeak = st.number_input("oldpeak (ST depression)", min_value=0.0, max_value=10.0, value=float(st.session_state.features['oldpeak']), step=0.1, format="%.1f")
        
    with col3:
        cp = st.selectbox("cp (chest pain type 1..4)", options=[1, 2, 3, 4], index=[1, 2, 3, 4].index(int(st.session_state.features['cp'])))
        restecg = st.selectbox("restecg (0..2)", options=[0, 1, 2], index=[0, 1, 2].index(int(st.session_state.features['restecg'])))
        slope = st.selectbox("slope (1..3)", options=[1, 2, 3], index=[1, 2, 3].index(int(st.session_state.features['slope'])))
        
    with col4:
        trestbps = st.number_input("trestbps (resting BP mmHg)", min_value=50, max_value=300, value=int(st.session_state.features['trestbps']), step=1)
        thalach = st.number_input("thalach (max heart rate)", min_value=50, max_value=250, value=int(st.session_state.features['thalach']), step=1)
        ca = st.selectbox("ca (major vessels 0..3)", options=[0, 1, 2, 3], index=[0, 1, 2, 3].index(int(st.session_state.features['ca'])))
        
    thal = st.selectbox("thal (3=normal, 6=fixed, 7=reversible)", options=[3, 6, 7], index=[3, 6, 7].index(int(st.session_state.features['thal'])))
    
    # Keep session state updated with inputs
    st.session_state.features = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol, 'fbs': fbs,
        'restecg': restecg, 'thalach': thalach, 'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    
    # Bottom layout: Select Example Patient on left, Predict button on right
    bottom_col1, bottom_col2 = st.columns([1.2, 1.0])
    with bottom_col1:
        st.write("**Select Example Patient**")
        selected_example = st.selectbox(
            "Select Example Patient",
            options=list(EXAMPLES.keys()),
            key="selected_patient",
            on_change=on_patient_change,
            label_visibility="collapsed"
        )
    with bottom_col2:
        st.write(" ")
        st.write(" ")
        predict_clicked = st.button("🔍 Predict", use_container_width=True)

# Run predictions when Predict button is clicked
# Determine if we need to predict
auto_predict = st.session_state.get('selected_patient', 'Manual Input') != "Manual Input"

if predict_clicked or auto_predict:
    # 1. Scale input features matching model scale
    scaled_input = {
        'age': (age - MEANS['age']) / STDS['age'],
        'trestbps': (trestbps - MEANS['trestbps']) / STDS['trestbps'],
        'chol': (chol - MEANS['chol']) / STDS['chol'],
        'thalach': (thalach - MEANS['thalach']) / STDS['thalach'],
        'oldpeak': (oldpeak - MEANS['oldpeak']) / STDS['oldpeak'],
        'sex': float(sex),
        'cp': (cp - 1) / 3.0,
        'fbs': float(fbs),
        'restecg': restecg / 2.0,
        'exang': float(exang),
        'slope': (slope - 1) / 2.0,
        'ca': ca / 3.0,
        'thal': 0.0 if thal == 3 else (0.75 if thal == 6 else 1.0)
    }
    
    # Format to DataFrame matching columns order
    sample_df = pd.DataFrame([scaled_input])[feature_cols]
    
    model_predictions = []
    
    for name, clf in trained_models.items():
        probs = clf.predict_proba(sample_df)[0]
        pred = int(clf.predict(sample_df)[0])
        confidence = probs[pred]
        model_predictions.append({
            'Model': name,
            'Prediction': "Heart Disease" if pred == 1 else "No Heart Disease",
            'Confidence': confidence,
            'Val_Accuracy': val_accuracies[name],
            'Test_Accuracy': test_accuracies[name]
        })
        
    pred_df = pd.DataFrame(model_predictions)
    
    # Visualization using Matplotlib
    # Visualization using Matplotlib
    with right_col:
        st.markdown('<div class="chart-badge">📊 Model Predictions Overview</div>', unsafe_allow_html=True)
        
        colors = ['#2E7D32' if p == "No Heart Disease" else '#C62828' for p in pred_df['Prediction']]
        fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
        
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        fig.patch.set_edgecolor('#333333')
        fig.patch.set_linewidth(1.5)
        
        ax.grid(axis='y', linestyle='-', alpha=0.3, color='gray', zorder=0)
        
        # Plot bars and auto-annotate percentages
        bars = ax.bar(pred_df['Model'], pred_df['Confidence'], color=colors, width=0.6, zorder=3)
        ax.bar_label(bars, labels=[f"{int(c * 100)}%" for c in pred_df['Confidence']], padding=3, color='black', fontweight='bold', fontsize=9)
        
        # Write vertical labels inside bars
        for bar, (_, row) in zip(bars, pred_df.iterrows()):
            icon = "✔" if row['Prediction'] == "No Heart Disease" else "❤"
            lbl_text = f"{icon} {row['Prediction']}"
            ax.text(bar.get_x() + bar.get_width()/2.0, bar.get_height() / 2.0, lbl_text,
                    ha='center', va='center', color='white', rotation=90, fontsize=8.5, fontweight='bold')
            
        ax.set_title("Model Predictions", fontsize=12, fontweight='bold', pad=15, color='black')
        ax.set_ylim(0, 1.1)
        ax.set_yticks(np.arange(0, 1.1, 0.2))
        ax.set_xticks(np.arange(len(pred_df['Model'])))
        ax.set_xticklabels(pred_df['Model'], rotation=30, ha='right', fontsize=8, color='black')
        
        for spine in ax.spines.values():
            spine.set_edgecolor('#cccccc')
            
        plt.tight_layout()
        st.pyplot(fig)
else:
    with right_col:
        st.info("Click the 'Predict' button on the left to run predictions and visualize the multi-model comparison dashboard.")
