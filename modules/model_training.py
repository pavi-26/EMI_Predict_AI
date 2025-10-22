import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from xgboost import XGBClassifier, XGBRegressor
import streamlit as st
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_classification_model = None
        self.best_regression_model = None
        
    def train_classification_models(self, X_train, X_val, y_train, y_val, feature_names):
        """Train multiple classification models"""
        st.info("Training Classification Models...")
        
        classification_models = {
            'Logistic_Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random_Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': XGBClassifier(random_state=42, n_estimators=100),
            'Decision_Tree': DecisionTreeClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True)
        }
        
        results = {}
        
        for name, model in classification_models.items():
            try:
                # Start MLflow run
                with mlflow.start_run(run_name=f"Classification_{name}"):
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Predictions
                    y_pred = model.predict(X_val)
                    y_pred_proba = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_val, y_pred)
                    precision = precision_score(y_val, y_pred, average='weighted', zero_division=0)
                    recall = recall_score(y_val, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)
                    
                    # Log parameters
                    params = model.get_params()
                    for param, value in params.items():
                        mlflow.log_param(param, value)
                    
                    # Log metrics
                    mlflow.log_metric("accuracy", accuracy)
                    mlflow.log_metric("precision", precision)
                    mlflow.log_metric("recall", recall)
                    mlflow.log_metric("f1_score", f1)
                    
                    # Log model with signature
                    signature = infer_signature(X_train, model.predict(X_train))
                    mlflow.sklearn.log_model(
                        model, 
                        f"classification_model_{name}",
                        signature=signature
                    )
                    
                    results[name] = {
                        'model': model,
                        'accuracy': accuracy,
                        'precision': precision,
                        'recall': recall,
                        'f1_score': f1,
                        'feature_names': feature_names
                    }
                    
                    st.success(f"{name} - Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")
                    
            except Exception as e:
                st.error(f"Error training {name}: {str(e)}")
                continue
        
        # Select best model
        if results:
            self.best_classification_model = max(results.items(), key=lambda x: x[1]['f1_score'])
            st.success(f"Best Classification Model: {self.best_classification_model[0]} with F1-Score: {self.best_classification_model[1]['f1_score']:.4f}")
        
        return results
    
    def train_regression_models(self, X_train, X_val, y_train, y_val, feature_names):
        """Train multiple regression models"""
        st.info("Training Regression Models...")
        
        regression_models = {
            'Linear_Regression': LinearRegression(),
            'Random_Forest_Regressor': RandomForestRegressor(random_state=42, n_estimators=100),
            'XGBoost_Regressor': XGBRegressor(random_state=42, n_estimators=100),
            'Decision_Tree_Regressor': DecisionTreeRegressor(random_state=42),
            'SVR': SVR()
        }
        
        results = {}
        
        for name, model in regression_models.items():
            try:
                # Start MLflow run
                with mlflow.start_run(run_name=f"Regression_{name}"):
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Predictions
                    y_pred = model.predict(X_val)
                    
                    # Calculate metrics
                    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                    mae = mean_absolute_error(y_val, y_pred)
                    r2 = r2_score(y_val, y_pred)
                    mape = np.mean(np.abs((y_val - y_pred) / (np.abs(y_val) + 1e-6))) * 100
                    
                    # Log parameters
                    params = model.get_params()
                    for param, value in params.items():
                        mlflow.log_param(param, value)
                    
                    # Log metrics
                    mlflow.log_metric("rmse", rmse)
                    mlflow.log_metric("mae", mae)
                    mlflow.log_metric("r2", r2)
                    mlflow.log_metric("mape", mape)
                    
                    # Log model with signature
                    signature = infer_signature(X_train, model.predict(X_train))
                    mlflow.sklearn.log_model(
                        model, 
                        f"regression_model_{name}",
                        signature=signature
                    )
                    
                    results[name] = {
                        'model': model,
                        'rmse': rmse,
                        'mae': mae,
                        'r2': r2,
                        'mape': mape,
                        'feature_names': feature_names
                    }
                    
                    st.success(f"{name} - RMSE: {rmse:.2f}, R²: {r2:.4f}")
                    
            except Exception as e:
                st.error(f"Error training {name}: {str(e)}")
                continue
        
        # Select best model
        if results:
            self.best_regression_model = min(results.items(), key=lambda x: x[1]['rmse'])
            st.success(f"Best Regression Model: {self.best_regression_model[0]} with RMSE: {self.best_regression_model[1]['rmse']:.2f}")
        
        return results
    
    def predict_emi_eligibility(self, model, data):
        """Predict EMI eligibility using trained classification model"""
        try:
            prediction = model.predict(data)
            prediction_proba = model.predict_proba(data) if hasattr(model, "predict_proba") else None
            return prediction, prediction_proba
        except Exception as e:
            st.error(f"Error in prediction: {str(e)}")
            return None, None
    
    def predict_max_emi(self, model, data):
        """Predict maximum EMI amount using trained regression model"""
        try:
            prediction = model.predict(data)
            return prediction
        except Exception as e:
            st.error(f"Error in prediction: {str(e)}")
            return None