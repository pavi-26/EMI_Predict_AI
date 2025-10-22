import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import streamlit as st

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer_num = SimpleImputer(strategy='median')
        self.imputer_cat = SimpleImputer(strategy='most_frequent')
        
    def preprocess_data(self, data, target_classification, target_regression):
        """Preprocess the dataset for machine learning"""
        try:
            # Create a copy of the data
            df = data.copy()
            
            st.info("Starting data preprocessing...")
            
            # Handle missing values
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            categorical_cols = df.select_dtypes(include=['object']).columns
            
            # Impute missing values
            if df[numeric_cols].isnull().sum().sum() > 0:
                df[numeric_cols] = self.imputer_num.fit_transform(df[numeric_cols])
                
            if df[categorical_cols].isnull().sum().sum() > 0:
                df[categorical_cols] = self.imputer_cat.fit_transform(df[categorical_cols])
            
            # Encode categorical variables
            for col in categorical_cols:
                if col not in [target_classification]:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            
            # Encode target variable if categorical
            if target_classification in df.columns:
                le_target = LabelEncoder()
                df[target_classification] = le_target.fit_transform(df[target_classification])
                self.label_encoders[target_classification] = le_target
            
            st.success("Data preprocessing completed successfully!")
            return df
            
        except Exception as e:
            st.error(f"Error in preprocessing: {str(e)}")
            return None
    
    def split_data(self, df, target_classification, target_regression, test_size=0.2, val_size=0.2):
        """Split data into train, validation, and test sets"""
        try:
            # Features for classification (exclude regression target)
            features_classification = [col for col in df.columns if col not in [target_classification, target_regression]]
            X_class = df[features_classification]
            y_class = df[target_classification]
            
            # Features for regression (exclude classification target)
            features_regression = [col for col in df.columns if col not in [target_classification, target_regression]]
            X_reg = df[features_regression]
            y_reg = df[target_regression]
            
            # Split classification data
            X_class_train, X_class_test, y_class_train, y_class_test = train_test_split(
                X_class, y_class, test_size=test_size, random_state=42, stratify=y_class
            )
            
            X_class_train, X_class_val, y_class_train, y_class_val = train_test_split(
                X_class_train, y_class_train, test_size=val_size, random_state=42, stratify=y_class_train
            )
            
            # Split regression data
            X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
                X_reg, y_reg, test_size=test_size, random_state=42
            )
            
            X_reg_train, X_reg_val, y_reg_train, y_reg_val = train_test_split(
                X_reg_train, y_reg_train, test_size=val_size, random_state=42
            )
            
            st.success("Data split completed successfully!")
            
            return {
                'classification': {
                    'X_train': X_class_train, 'X_val': X_class_val, 'X_test': X_class_test,
                    'y_train': y_class_train, 'y_val': y_class_val, 'y_test': y_class_test
                },
                'regression': {
                    'X_train': X_reg_train, 'X_val': X_reg_val, 'X_test': X_reg_test,
                    'y_train': y_reg_train, 'y_val': y_reg_val, 'y_test': y_reg_test
                }
            }
            
        except Exception as e:
            st.error(f"Error in data splitting: {str(e)}")
            return None