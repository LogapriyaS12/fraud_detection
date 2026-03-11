import streamlit as st
import pandas as pd
import numpy as np
import os
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

import shap
import lime
import lime.lime_tabular

# -------------------------- Config --------------------------
st.set_page_config(page_title="Explainable AI Fraud Detection", page_icon="🔍", layout="wide")

st.title("🔍 Explainable AI Fraud Detection Dashboard")
st.markdown("**Clear text explanations** using SHAP and LIME — understand why every prediction is made.")

# -------------------------- Load Training Data --------------------------
@st.cache_resource
def load_training_data():
    path = "creditcard.csv"
    if not os.path.exists(path):
        with st.spinner("Downloading dataset..."):
            url = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
            r = requests.get(url)
            with open(path, "wb") as f:
                f.write(r.content)
    return pd.read_csv(path)

df = load_training_data()

# -------------------------- Train Model & Explainers --------------------------
@st.cache_resource
def train_model_and_explainers():
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    with st.spinner("Training model..."):
        model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_proba)

    background = shap.sample(X_train_scaled, 100)
    explainer = shap.TreeExplainer(model, background)

    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train_scaled,
        feature_names=X.columns,
        class_names=['Legitimate', 'Fraud'],
        mode='classification'
    )

    return model, scaler, X_test, pd.DataFrame(X_test_scaled, columns=X.columns), y_test, y_pred, y_proba, explainer, lime_explainer, X.columns.tolist(), roc_auc

(model, scaler, X_test_orig, X_test_scaled, y_test, y_pred, y_proba, explainer, lime_explainer, feature_names, training_roc_auc) = train_model_and_explainers()

st.success(f"✅ Model trained! ROC-AUC on training test set: {training_roc_auc:.4f}")

# -------------------------- Sidebar: Choose Mode --------------------------
st.sidebar.header("📂 Choose Data Source")
data_mode = st.sidebar.radio(
    "Select mode:",
    ["Use Training Test Set", "Upload New Dataset"]
)

# -------------------------- Mode 1: Training Test Set --------------------------
if data_mode == "Use Training Test Set":
    st.sidebar.header("🔎 Select Transaction")
    idx = st.sidebar.selectbox(
        "Choose transaction",
        options=range(len(X_test_orig)),
        format_func=lambda i: f"Transaction {i} → {'🟥 Fraud' if y_test.iloc[i] == 1 else '🟩 Legitimate'} (True label)"
    )

    row_orig = X_test_orig.iloc[idx]
    row_scaled = X_test_scaled.iloc[idx].values.reshape(1, -1)
    pred = y_pred[idx]
    prob = y_proba[idx]
    true_label = y_test.iloc[idx]

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Prediction")
        if pred == 1:
            st.error("🚨 **FRAUD DETECTED**")
        else:
            st.success("✅ **LEGITIMATE TRANSACTION**")
        st.metric("Fraud Probability", f"{prob:.2%}")
        
        st.info(f"**True Label:** {'Fraud' if true_label == 1 else 'Legitimate'}")

        st.subheader("All Transaction Features (Original Values)")
        st.dataframe(
            row_orig.to_frame().T,
            use_container_width=True,
            hide_index=True
        )

    # SHAP Explanation
    with col2:
        st.subheader("SHAP Explanation – All Features")

        with st.spinner("Computing SHAP values..."):
            shap_vals = explainer.shap_values(row_scaled)

            if isinstance(shap_vals, list):
                shap_val = shap_vals[1][0]
            elif shap_vals.ndim == 3:
                shap_val = shap_vals[0, :, 1]
            elif shap_vals.ndim == 2:
                shap_val = shap_vals[0]
            else:
                shap_val = shap_vals.flatten()

            if isinstance(explainer.expected_value, (list, np.ndarray)):
                base_value = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value[0]
            else:
                base_value = explainer.expected_value

            shap_df = pd.DataFrame({
                "Feature": row_orig.index,
                "Value": row_orig.round(4).values,
                "SHAP Impact": shap_val.round(4)
            })
            shap_df["Effect"] = np.where(
                shap_df["SHAP Impact"] > 0,
                "Increases fraud risk",
                "Decreases fraud risk"
            )

            st.dataframe(
                shap_df.sort_values("SHAP Impact", key=abs, ascending=False),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("**Select a feature for detailed explanation**")
            selected_feature = st.selectbox("Choose feature", shap_df["Feature"].tolist())

            if selected_feature:
                feat_data = shap_df[shap_df["Feature"] == selected_feature].iloc[0]
                impact = feat_data["SHAP Impact"]
                effect = feat_data["Effect"]
                value = feat_data["Value"]

                st.markdown(f"### {selected_feature} = {value}")
                st.markdown(f"This feature **{effect.lower()}**.")
                st.markdown(f"SHAP contribution: **{impact:+.4f}** (positive = toward fraud, negative = toward legitimate)")

    # LIME Explanation
    st.markdown("---")
    st.subheader("LIME Explanation – All Features (Simple Local Model)")

    with st.spinner("Computing LIME explanation..."):
        lime_exp = lime_explainer.explain_instance(
            row_scaled.flatten(),
            model.predict_proba,
            num_features=len(X_test_orig.columns)
        )
        lime_data = lime_exp.as_list()

        lime_df = pd.DataFrame(lime_data, columns=["Feature & Range", "LIME Weight"])
        lime_df["Feature"] = lime_df["Feature & Range"].apply(
            lambda x: x.split(" ")[0] if "<" in x or ">" in x else x.split(" = ")[0]
        )
        lime_df["Effect"] = np.where(
            lime_df["LIME Weight"] > 0,
            "Increases fraud risk",
            "Decreases fraud risk"
        )

        st.dataframe(
            lime_df[["Feature", "Feature & Range", "LIME Weight", "Effect"]],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("**Select a feature for LIME explanation**")
        lime_selected = st.selectbox("Choose feature (LIME)", lime_df["Feature"].tolist(), key="lime_select")

        if lime_selected:
            lime_row = lime_df[lime_df["Feature"] == lime_selected].iloc[0]
            weight = lime_row["LIME Weight"]
            range_desc = lime_row["Feature & Range"]
            effect = lime_row["Effect"]

            st.markdown(f"### {range_desc}")
            st.markdown(f"LIME says this feature **{effect.lower()}**.")
            st.markdown(f"Weight: **{weight:+.4f}** (positive = toward fraud)")

# -------------------------- Mode 2: Upload New Dataset --------------------------
else:
    st.sidebar.header("📤 Upload New Dataset")
    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="Upload a CSV with the same features as training data (Time, V1-V28, Amount). Class column is optional."
    )

    if uploaded_file is not None:
        try:
            new_data = pd.read_csv(uploaded_file)
            
            st.subheader("📊 Uploaded Dataset Preview")
            st.dataframe(new_data.head(10), use_container_width=True)
            st.info(f"Total transactions uploaded: **{len(new_data)}**")

            # Validate features
            has_class = 'Class' in new_data.columns
            required_features = [f for f in feature_names if f != 'Class'] if 'Class' in feature_names else feature_names
            
            missing_features = [f for f in required_features if f not in new_data.columns]
            
            if missing_features:
                st.error(f"❌ Missing required features: {', '.join(missing_features)}")
                st.info(f"Required features: {', '.join(required_features)}")
            else:
                # Prepare data
                X_new = new_data[required_features]
                X_new_scaled = scaler.transform(X_new)
                
                # Make predictions
                with st.spinner("Making predictions..."):
                    predictions = model.predict(X_new_scaled)
                    probabilities = model.predict_proba(X_new_scaled)[:, 1]
                
                # Results summary
                st.subheader("📈 Prediction Results Summary")
                col1, col2, col3 = st.columns(3)
                
                fraud_count = np.sum(predictions == 1)
                legit_count = np.sum(predictions == 0)
                
                col1.metric("Total Transactions", len(new_data))
                col2.metric("🚨 Predicted Fraud", fraud_count)
                col3.metric("✅ Predicted Legitimate", legit_count)
                
                # If Class column exists, show evaluation metrics
                if has_class:
                    st.subheader("🎯 Model Performance on Uploaded Data")
                    y_true = new_data['Class']
                    
                    roc_auc_new = roc_auc_score(y_true, probabilities)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("ROC-AUC Score", f"{roc_auc_new:.4f}")
                    
                    with col2:
                        cm = confusion_matrix(y_true, predictions)
                        st.text("Confusion Matrix:")
                        st.text(f"TN: {cm[0,0]}  FP: {cm[0,1]}\nFN: {cm[1,0]}  TP: {cm[1,1]}")
                
                # Add predictions to dataframe
                results_df = new_data.copy()
                results_df['Predicted_Class'] = predictions
                results_df['Fraud_Probability'] = probabilities
                results_df['Prediction_Label'] = results_df['Predicted_Class'].map({0: 'Legitimate', 1: 'Fraud'})
                
                # Show results
                st.subheader("🔍 Detailed Predictions")
                
                # Filter options
                filter_option = st.radio(
                    "Filter by:",
                    ["All Transactions", "Predicted Fraud Only", "Predicted Legitimate Only"]
                )
                
                if filter_option == "Predicted Fraud Only":
                    display_df = results_df[results_df['Predicted_Class'] == 1]
                elif filter_option == "Predicted Legitimate Only":
                    display_df = results_df[results_df['Predicted_Class'] == 0]
                else:
                    display_df = results_df
                
                st.dataframe(
                    display_df[['Predicted_Class', 'Prediction_Label', 'Fraud_Probability'] + 
                              (['Class'] if has_class else []) + 
                              required_features[:5]],  # Show first 5 features
                    use_container_width=True
                )
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions as CSV",
                    data=csv,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )
                
                # Individual transaction explanation
                st.markdown("---")
                st.subheader("🔬 Explain Individual Transaction")
                
                transaction_idx = st.selectbox(
                    "Select transaction to explain:",
                    options=range(len(display_df)),
                    format_func=lambda i: f"Transaction {display_df.index[i]} → {display_df.iloc[i]['Prediction_Label']} ({display_df.iloc[i]['Fraud_Probability']:.2%})"
                )
                
                if transaction_idx is not None:
                    actual_idx = display_df.index[transaction_idx]
                    row_orig = X_new.iloc[actual_idx]
                    row_scaled = X_new_scaled[actual_idx].reshape(1, -1)
                    pred = predictions[actual_idx]
                    prob = probabilities[actual_idx]
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.subheader("Prediction")
                        if pred == 1:
                            st.error("🚨 **FRAUD DETECTED**")
                        else:
                            st.success("✅ **LEGITIMATE TRANSACTION**")
                        st.metric("Fraud Probability", f"{prob:.2%}")
                        
                        if has_class:
                            true_label = new_data.iloc[actual_idx]['Class']
                            st.info(f"**True Label:** {'Fraud' if true_label == 1 else 'Legitimate'}")
                        
                        st.subheader("Transaction Features")
                        st.dataframe(
                            row_orig.to_frame().T,
                            use_container_width=True,
                            hide_index=True
                        )
                    
                    with col2:
                        st.subheader("SHAP Explanation")
                        
                        with st.spinner("Computing SHAP values..."):
                            shap_vals = explainer.shap_values(row_scaled)
                            
                            if isinstance(shap_vals, list):
                                shap_val = shap_vals[1][0]
                            elif shap_vals.ndim == 3:
                                shap_val = shap_vals[0, :, 1]
                            elif shap_vals.ndim == 2:
                                shap_val = shap_vals[0]
                            else:
                                shap_val = shap_vals.flatten()
                            
                            shap_df = pd.DataFrame({
                                "Feature": row_orig.index,
                                "Value": row_orig.round(4).values,
                                "SHAP Impact": shap_val.round(4)
                            })
                            shap_df["Effect"] = np.where(
                                shap_df["SHAP Impact"] > 0,
                                "Increases fraud risk",
                                "Decreases fraud risk"
                            )
                            
                            st.dataframe(
                                shap_df.sort_values("SHAP Impact", key=abs, ascending=False).head(10),
                                use_container_width=True,
                                hide_index=True
                            )
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please ensure your CSV has the correct format and features.")
    else:
        st.info("👆 Please upload a CSV file to begin testing")
        st.markdown("""
        ### Expected CSV Format:
        - **Required columns:** Time, V1, V2, ..., V28, Amount (30 features total)
        - **Optional column:** Class (0 = Legitimate, 1 = Fraud) - for performance evaluation
        - Same format as the training dataset
        
        ### What you'll get:
        - Fraud predictions for all transactions
        - Fraud probability scores
        - Performance metrics (if Class column provided)
        - SHAP/LIME explanations for individual transactions
        - Downloadable results
        """)

