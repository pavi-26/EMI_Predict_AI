import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Set page configuration
st.set_page_config(
    page_title="EMI Eligibility Analysis",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load data with multiple file location attempts
@st.cache_data
def load_data():
    # Try different possible file locations and names
    possible_paths = [
        'emi_prediction_dataset.csv',
        'emi_prediction_dataset.csv',
        './data/emi_prediction_dataset.csv',
        '../emi_prediction_dataset.csv'
    ]
    
    for file_path in possible_paths:
        try:
            if os.path.exists(file_path):
                data = pd.read_csv(file_path)
                st.success(f"✅ Dataset loaded successfully from: {file_path}")
                return data
        except Exception as e:
            continue
    
    # If no file found, show upload option
    st.error("❌ CSV file not found in common locations.")
    st.info("📁 Please upload your EMI prediction dataset CSV file:")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.success("✅ Dataset uploaded successfully!")
            return data
        except Exception as e:
            st.error(f"Error reading uploaded file: {str(e)}")
            return None
    else:
        st.warning("👆 Please upload your CSV file to continue")
        return None

def preprocess_data(data):
    """Clean and preprocess the data"""
    if data is None:
        return None
        
    # Create a copy to avoid modifying cached data
    data_clean = data.copy()
    
    # Clean column names
    data_clean.columns = data_clean.columns.str.strip().str.lower()
    
    # Handle data types and missing values
    numeric_columns = ['age', 'monthly_salary', 'years_of_employment', 'monthly_rent', 
                     'family_size', 'dependents', 'school_fees', 'college_fees', 
                     'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
                     'current_emi_amount', 'credit_score', 'bank_balance', 'emergency_fund',
                     'requested_amount', 'requested_tenure', 'max_monthly_emi']
    
    for col in numeric_columns:
        if col in data_clean.columns:
            # Convert to numeric, coerce errors to NaN
            data_clean[col] = pd.to_numeric(data_clean[col], errors='coerce')
            # Fill NaN with 0 for these columns (assuming missing means 0)
            data_clean[col] = data_clean[col].fillna(0)
    
    # Clean categorical columns
    categorical_columns = ['gender', 'marital_status', 'education', 'employment_type', 
                         'company_type', 'house_type', 'existing_loans', 'emi_scenario', 'emi_eligibility']
    
    for col in categorical_columns:
        if col in data_clean.columns:
            data_clean[col] = data_clean[col].astype(str).str.strip().str.title()
    
    return data_clean

def main():
    st.title("📊 EMI Eligibility Prediction Analysis")
    st.markdown("### Comprehensive Analysis of Loan Eligibility Factors")
    
    # Load and preprocess data
    raw_data = load_data()
    
    if raw_data is None:
        # Show current directory files to help user
        st.info("📋 Current directory files:")
        try:
            files = os.listdir('.')
            csv_files = [f for f in files if f.endswith('.csv')]
            if csv_files:
                st.write("Available CSV files:")
                for file in csv_files:
                    st.write(f" - {file}")
            else:
                st.write("No CSV files found in current directory")
        except:
            st.write("Unable to list directory contents")
        st.stop()
    
    data = preprocess_data(raw_data)
    
    # Sidebar
    st.sidebar.title("Navigation")
    analysis_type = st.sidebar.selectbox(
        "Select Analysis Type",
        ["Dataset Overview", "Demographic Analysis", "Financial Analysis", 
         "Eligibility Factors", "Predictive Insights", "Data Explorer"]
    )
    
    # Main content based on selection
    if analysis_type == "Dataset Overview":
        show_dataset_overview(data)
    elif analysis_type == "Demographic Analysis":
        show_demographic_analysis(data)
    elif analysis_type == "Financial Analysis":
        show_financial_analysis(data)
    elif analysis_type == "Eligibility Factors":
        show_eligibility_factors(data)
    elif analysis_type == "Predictive Insights":
        show_predictive_insights(data)
    elif analysis_type == "Data Explorer":
        show_data_explorer(data)

def show_dataset_overview(data):
    st.header("📋 Dataset Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_records = len(data)
        st.metric("Total Records", f"{total_records:,}")
        eligible_count = len(data[data['emi_eligibility'] == 'Eligible'])
        st.metric("Eligible Applicants", f"{eligible_count:,}")
    
    with col2:
        not_eligible_count = len(data[data['emi_eligibility'] == 'Not_Eligible'])
        st.metric("Non-Eligible Applicants", f"{not_eligible_count:,}")
        eligible_rate = (eligible_count / total_records) * 100
        st.metric("Eligibility Rate", f"{eligible_rate:.1f}%")
    
    with col3:
        high_risk_count = len(data[data['emi_eligibility'] == 'High_Risk'])
        st.metric("High Risk", f"{high_risk_count:,}")
        avg_credit_score = data['credit_score'].mean()
        st.metric("Average Credit Score", f"{avg_credit_score:.0f}")
    
    with col4:
        avg_salary = data['monthly_salary'].mean()
        st.metric("Average Monthly Salary", f"₹{avg_salary:,.0f}")
        total_requested = data['requested_amount'].sum()
        st.metric("Total Requested Amount", f"₹{total_requested:,.0f}")
    
    # Display first few rows
    st.subheader("Sample Data (First 10 Rows)")
    st.dataframe(data.head(10), use_container_width=True)
    
    # Dataset information
    st.subheader("Dataset Information")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write("**Data Types and Missing Values:**")
        info_data = []
        for col in data.columns:
            info_data.append({
                'Column': col,
                'Data Type': str(data[col].dtype),
                'Non-Null Count': data[col].count(),
                'Null Count': data[col].isnull().sum(),
                'Unique Values': data[col].nunique()
            })
        info_df = pd.DataFrame(info_data)
        st.dataframe(info_df, use_container_width=True)
    
    with col2:
        st.write("**Basic Statistics:**")
        st.dataframe(data.describe(), use_container_width=True)

def show_demographic_analysis(data):
    st.header("👥 Demographic Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Age Distribution", "Gender Analysis", "Education Level", "Employment & Marital Status"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(data, x='age', color='emi_eligibility', 
                             title="Age Distribution by Eligibility Status",
                             nbins=20, barmode='overlay',
                             labels={'age': 'Age', 'count': 'Count'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Age statistics by eligibility
            age_stats = data.groupby('emi_eligibility')['age'].agg(['mean', 'median', 'min', 'max']).reset_index()
            st.write("**Age Statistics by Eligibility:**")
            st.dataframe(age_stats, use_container_width=True)
            
            # Age vs Salary scatter
            fig = px.scatter(data, x='age', y='monthly_salary', color='emi_eligibility',
                           title="Age vs Monthly Salary by Eligibility",
                           hover_data=['gender', 'education'],
                           labels={'age': 'Age', 'monthly_salary': 'Monthly Salary (₹)'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # Gender distribution pie chart
            gender_counts = data['gender'].value_counts()
            fig = px.pie(values=gender_counts.values, names=gender_counts.index,
                        title="Gender Distribution in Dataset")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Eligibility by gender
            gender_eligibility = pd.crosstab(data['gender'], data['emi_eligibility'], normalize='index') * 100
            fig = px.bar(gender_eligibility, title="Eligibility Rate by Gender (%)",
                        labels={'value': 'Percentage', 'gender': 'Gender'},
                        barmode='group')
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            # Education distribution
            edu_counts = data['education'].value_counts()
            fig = px.bar(x=edu_counts.index, y=edu_counts.values,
                        title="Education Level Distribution",
                        labels={'x': 'Education Level', 'y': 'Count'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Eligibility by education
            edu_eligibility = pd.crosstab(data['education'], data['emi_eligibility'], normalize='index') * 100
            fig = px.bar(edu_eligibility, title="Eligibility Rate by Education Level (%)",
                        labels={'value': 'Percentage', 'education': 'Education Level'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        col1, col2 = st.columns(2)
        
        with col1:
            # Employment type analysis
            emp_counts = data['employment_type'].value_counts()
            fig = px.pie(values=emp_counts.values, names=emp_counts.index,
                        title="Employment Type Distribution")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Marital status analysis
            marital_counts = data['marital_status'].value_counts()
            fig = px.pie(values=marital_counts.values, names=marital_counts.index,
                        title="Marital Status Distribution")
            st.plotly_chart(fig, use_container_width=True)

def show_financial_analysis(data):
    st.header("💰 Financial Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Income & Expenses", "Credit & Savings", "Loan Details", "Expense Breakdown"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Salary distribution by eligibility
            fig = px.box(data, x='emi_eligibility', y='monthly_salary',
                       title="Monthly Salary Distribution by Eligibility",
                       labels={'emi_eligibility': 'Eligibility', 'monthly_salary': 'Monthly Salary (₹)'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Total expenses calculation
            expense_cols = ['school_fees', 'college_fees', 'travel_expenses', 
                          'groceries_utilities', 'other_monthly_expenses', 'monthly_rent']
            available_expense_cols = [col for col in expense_cols if col in data.columns]
            data['total_expenses'] = data[available_expense_cols].sum(axis=1)
            data['disposable_income'] = data['monthly_salary'] - data['total_expenses']
            
            fig = px.box(data, x='emi_eligibility', y='disposable_income',
                       title="Disposable Income by Eligibility",
                       labels={'emi_eligibility': 'Eligibility', 'disposable_income': 'Disposable Income (₹)'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # Credit score analysis
            fig = px.box(data, x='emi_eligibility', y='credit_score',
                       title="Credit Score Distribution by Eligibility",
                       labels={'emi_eligibility': 'Eligibility', 'credit_score': 'Credit Score'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Bank balance vs emergency fund
            fig = px.scatter(data, x='bank_balance', y='emergency_fund', 
                           color='emi_eligibility', 
                           title="Bank Balance vs Emergency Fund",
                           labels={'bank_balance': 'Bank Balance (₹)', 'emergency_fund': 'Emergency Fund (₹)'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            # Loan type distribution
            loan_counts = data['emi_scenario'].value_counts()
            fig = px.bar(x=loan_counts.index, y=loan_counts.values,
                        title="Loan Type Distribution",
                        labels={'x': 'Loan Type', 'y': 'Count'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Requested amount vs tenure
            fig = px.scatter(data, x='requested_amount', y='requested_tenure',
                           color='emi_eligibility',
                           title="Requested Amount vs Tenure",
                           labels={'requested_amount': 'Requested Amount (₹)', 'requested_tenure': 'Tenure (months)'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        # Expense composition
        expense_cols = ['school_fees', 'college_fees', 'travel_expenses', 
                      'groceries_utilities', 'other_monthly_expenses', 'monthly_rent']
        available_expense_cols = [col for col in expense_cols if col in data.columns]
        avg_expenses = data[available_expense_cols].mean()
        
        fig = px.pie(values=avg_expenses.values, names=avg_expenses.index,
                    title="Average Monthly Expense Composition")
        st.plotly_chart(fig, use_container_width=True)

def show_eligibility_factors(data):
    st.header("🎯 Eligibility Factors Analysis")
    
    # Key metrics comparison
    st.subheader("Key Metrics Comparison: Eligible vs Not Eligible")
    
    metrics = ['monthly_salary', 'credit_score', 'bank_balance', 'current_emi_amount', 
               'emergency_fund', 'requested_amount']
    
    for metric in metrics:
        if metric in data.columns:
            col1, col2 = st.columns([3, 1])
            
            with col1:
                fig = px.box(data, x='emi_eligibility', y=metric,
                           title=f"{metric.replace('_', ' ').title()} Distribution")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                eligible_mean = data[data['emi_eligibility'] == 'Eligible'][metric].mean()
                not_eligible_mean = data[data['emi_eligibility'] == 'Not_Eligible'][metric].mean()
                high_risk_mean = data[data['emi_eligibility'] == 'High_Risk'][metric].mean() if 'High_Risk' in data['emi_eligibility'].values else 0
                
                st.metric("Eligible Avg", f"{eligible_mean:,.0f}")
                st.metric("Not Eligible Avg", f"{not_eligible_mean:,.0f}")
                if high_risk_mean > 0:
                    st.metric("High Risk Avg", f"{high_risk_mean:,.0f}")

def show_predictive_insights(data):
    st.header("🔮 Predictive Insights")
    
    st.info("""
    This section provides insights that could be used for building predictive models 
    for EMI eligibility assessment based on patterns in the data.
    """)
    
    # Key decision patterns
    st.subheader("Key Decision Patterns")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Credit Score Analysis
        credit_threshold = 700
        above_threshold = data[data['credit_score'] >= credit_threshold]
        below_threshold = data[data['credit_score'] < credit_threshold]
        
        if len(above_threshold) > 0:
            eligible_above = len(above_threshold[above_threshold['emi_eligibility'] == 'Eligible'])
            rate_above = (eligible_above / len(above_threshold)) * 100
        else:
            rate_above = 0
            
        if len(below_threshold) > 0:
            eligible_below = len(below_threshold[below_threshold['emi_eligibility'] == 'Eligible'])
            rate_below = (eligible_below / len(below_threshold)) * 100
        else:
            rate_below = 0
            
        st.metric(f"Eligibility Rate (Credit ≥ {credit_threshold})", f"{rate_above:.1f}%")
        st.metric(f"Eligibility Rate (Credit < {credit_threshold})", f"{rate_below:.1f}%")
    
    with col2:
        # Debt-to-Income Ratio Analysis
        data['dti_ratio'] = data['current_emi_amount'] / data['monthly_salary']
        dti_threshold = 0.4
        
        low_dti = data[data['dti_ratio'] <= dti_threshold]
        high_dti = data[data['dti_ratio'] > dti_threshold]
        
        if len(low_dti) > 0:
            eligible_low_dti = len(low_dti[low_dti['emi_eligibility'] == 'Eligible'])
            rate_low_dti = (eligible_low_dti / len(low_dti)) * 100
        else:
            rate_low_dti = 0
            
        if len(high_dti) > 0:
            eligible_high_dti = len(high_dti[high_dti['emi_eligibility'] == 'Eligible'])
            rate_high_dti = (eligible_high_dti / len(high_dti)) * 100
        else:
            rate_high_dti = 0
            
        st.metric(f"Eligibility Rate (DTI ≤ {dti_threshold})", f"{rate_low_dti:.1f}%")
        st.metric(f"Eligibility Rate (DTI > {dti_threshold})", f"{rate_high_dti:.1f}%")
    
    with col3:
        # Savings Buffer Analysis
        data['savings_buffer'] = data['bank_balance'] / data['monthly_salary']
        buffer_threshold = 3  # 3 months of salary
        
        good_buffer = data[data['savings_buffer'] >= buffer_threshold]
        low_buffer = data[data['savings_buffer'] < buffer_threshold]
        
        if len(good_buffer) > 0:
            eligible_good_buffer = len(good_buffer[good_buffer['emi_eligibility'] == 'Eligible'])
            rate_good_buffer = (eligible_good_buffer / len(good_buffer)) * 100
        else:
            rate_good_buffer = 0
            
        if len(low_buffer) > 0:
            eligible_low_buffer = len(low_buffer[low_buffer['emi_eligibility'] == 'Eligible'])
            rate_low_buffer = (eligible_low_buffer / len(low_buffer)) * 100
        else:
            rate_low_buffer = 0
            
        st.metric(f"Eligibility Rate (Savings ≥ {buffer_threshold}x salary)", f"{rate_good_buffer:.1f}%")
        st.metric(f"Eligibility Rate (Savings < {buffer_threshold}x salary)", f"{rate_low_buffer:.1f}%")

def show_data_explorer(data):
    st.header("🔍 Data Explorer")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("Filters")
        
        # Eligibility filter
        eligibility_options = data['emi_eligibility'].unique()
        eligibility_filter = st.multiselect(
            "Eligibility Status",
            options=eligibility_options,
            default=eligibility_options
        )
        
        # Gender filter
        gender_options = data['gender'].unique()
        gender_filter = st.multiselect(
            "Gender",
            options=gender_options,
            default=gender_options
        )
        
        # Employment type filter
        employment_options = data['employment_type'].unique()
        employment_filter = st.multiselect(
            "Employment Type",
            options=employment_options,
            default=employment_options
        )
    
    # Apply filters
    filtered_data = data.copy()
    
    if eligibility_filter:
        filtered_data = filtered_data[filtered_data['emi_eligibility'].isin(eligibility_filter)]
    
    if gender_filter:
        filtered_data = filtered_data[filtered_data['gender'].isin(gender_filter)]
    
    if employment_filter:
        filtered_data = filtered_data[filtered_data['employment_type'].isin(employment_filter)]
    
    with col2:
        st.subheader(f"Filtered Data ({len(filtered_data)} records)")
        st.dataframe(filtered_data, use_container_width=True)
        
        # Export option
        csv = filtered_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name="filtered_emi_data.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()