import pandas as pd
import numpy as np
import streamlit as st

class DataLoader:
    def __init__(self):
        self.data = None
        
    def load_data(self, file_path):
        """Load dataset from CSV file"""
        try:
            self.data = pd.read_csv(file_path)
            st.success(f"Dataset loaded successfully! Shape: {self.data.shape}")
            return self.data
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")
            return None
    
    def get_data_info(self):
        """Get basic information about the dataset"""
        if self.data is None:
            return None
            
        info = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict(),
            'numeric_columns': self.data.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': self.data.select_dtypes(include=['object']).columns.tolist()
        }
        return info
    
    def display_basic_info(self):
        """Display basic dataset information in Streamlit"""
        if self.data is not None:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Records", self.data.shape[0])
            with col2:
                st.metric("Total Features", self.data.shape[1] - 2)  # Excluding target variables
            with col3:
                st.metric("Missing Values", self.data.isnull().sum().sum())
            
            # Display data preview
            st.subheader("Data Preview")
            st.dataframe(self.data.head(10))
            
            # Display column information
            st.subheader("Column Information")
            col_info = pd.DataFrame({
                'Column Name': self.data.columns,
                'Data Type': self.data.dtypes,
                'Missing Values': self.data.isnull().sum(),
                'Unique Values': [self.data[col].nunique() for col in self.data.columns]
            })
            st.dataframe(col_info)