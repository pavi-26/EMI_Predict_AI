import pandas as pd
import numpy as np
import streamlit as st

class FeatureEngineer:
    def __init__(self):
        self.feature_names = []
        
    def create_financial_ratios(self, df):
        """Create financial ratio features"""
        try:
            st.info("Creating financial ratio features...")
            
            # Debt-to-Income Ratio (if applicable columns exist)
            if all(col in df.columns for col in ['current_emi_amount', 'monthly_salary']):
                df['debt_to_income_ratio'] = df['current_emi_amount'] / (df['monthly_salary'] + 1e-6)
            
            # Expense-to-Income Ratio
            if all(col in df.columns for col in ['travel_expenses', 'groceries_utilities', 'other_monthly_expenses', 'monthly_salary']):
                total_expenses = df['travel_expenses'] + df['groceries_utilities'] + df['other_monthly_expenses']
                df['expense_to_income_ratio'] = total_expenses / (df['monthly_salary'] + 1e-6)
            
            # Affordability Ratio
            if all(col in df.columns for col in ['monthly_salary', 'current_emi_amount']):
                df['affordability_ratio'] = (df['monthly_salary'] - df['current_emi_amount']) / (df['monthly_salary'] + 1e-6)
            
            # Savings Ratio
            if all(col in df.columns for col in ['bank_balance', 'monthly_salary']):
                df['savings_ratio'] = df['bank_balance'] / (df['monthly_salary'] * 12 + 1e-6)
            
            # Emergency Fund Coverage
            if all(col in df.columns for col in ['emergency_fund', 'monthly_salary']):
                df['emergency_fund_coverage'] = df['emergency_fund'] / (df['monthly_salary'] + 1e-6)
            
            # Risk Score based on multiple factors
            risk_score = 0
            if 'credit_score' in df.columns:
                risk_score += (850 - df['credit_score']) / 850 * 40  # 40% weight
            
            if 'debt_to_income_ratio' in df.columns:
                risk_score += np.clip(df['debt_to_income_ratio'] * 30, 0, 30)  # 30% weight
            
            if 'years_of_employment' in df.columns:
                risk_score += np.clip((5 - df['years_of_employment']) / 5 * 30, 0, 30)  # 30% weight
            
            df['risk_score'] = risk_score
            
            st.success(f"Created {len([col for col in df.columns if col not in self.feature_names])} new financial ratio features")
            
            return df
            
        except Exception as e:
            st.error(f"Error in feature engineering: {str(e)}")
            return df
    
    def create_interaction_features(self, df):
        """Create interaction features between key variables"""
        try:
            st.info("Creating interaction features...")
            
            # Age and Employment interaction
            if all(col in df.columns for col in ['age', 'years_of_employment']):
                df['age_employment_interaction'] = df['age'] * df['years_of_employment']
            
            # Salary and Credit Score interaction
            if all(col in df.columns for col in ['monthly_salary', 'credit_score']):
                df['salary_credit_interaction'] = df['monthly_salary'] * df['credit_score'] / 1000
            
            # Family size and expenses interaction
            if all(col in df.columns for col in ['family_size', 'groceries_utilities']):
                df['family_expense_ratio'] = df['groceries_utilities'] / (df['family_size'] + 1e-6)
            
            st.success("Interaction features created successfully!")
            
            return df
            
        except Exception as e:
            st.error(f"Error creating interaction features: {str(e)}")
            return df
    
    def get_feature_importance(self, model, feature_names):
        """Get feature importance from trained model"""
        try:
            if hasattr(model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                return importance_df
            else:
                return None
        except Exception as e:
            st.error(f"Error getting feature importance: {str(e)}")
            return None