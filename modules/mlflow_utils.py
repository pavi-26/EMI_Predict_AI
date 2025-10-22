import mlflow
from mlflow.tracking import MlflowClient
import streamlit as st
import pandas as pd
from datetime import datetime

class MLflowUtils:
    def __init__(self, tracking_uri="./mlruns"):
        try:
            mlflow.set_tracking_uri(tracking_uri)
            self.client = MlflowClient()
            st.success(f"MLflow tracking URI set to: {tracking_uri}")
        except Exception as e:
            st.error(f"Error initializing MLflow client: {str(e)}")
            self.client = None
        
    def get_experiments(self):
        """Get all experiments"""
        try:
            if self.client is None:
                return []
            experiments = self.client.search_experiments()
            return experiments
        except Exception as e:
            st.error(f"Error getting experiments: {str(e)}")
            return []
    
    def get_runs(self, experiment_id):
        """Get all runs for an experiment"""
        try:
            if self.client is None:
                return []
            runs = mlflow.search_runs(experiment_ids=[experiment_id])
            return runs
        except Exception as e:
            st.error(f"Error getting runs: {str(e)}")
            return []
    
    def get_run_details(self, run_id):
        """Get detailed information about a specific run"""
        try:
            if self.client is None:
                return None
            run = self.client.get_run(run_id)
            return run
        except Exception as e:
            st.error(f"Error getting run details: {str(e)}")
            return None
    
    def display_experiment_results(self):
        """Display MLflow experiment results in Streamlit"""
        try:
            if self.client is None:
                st.error("MLflow client not initialized")
                return
                
            experiments = self.get_experiments()
            
            if not experiments:
                st.info("No experiments found. Train some models first!")
                return
            
            for exp in experiments:
                st.subheader(f"Experiment: {exp.name}")
                
                runs = self.get_runs(exp.experiment_id)
                
                if runs is not None and not runs.empty:
                    # Display key metrics
                    st.write("**Experiment Runs Summary:**")
                    
                    # Select relevant columns
                    metric_cols = [col for col in runs.columns if col.startswith('metrics.')]
                    param_cols = [col for col in runs.columns if col.startswith('params.')]
                    
                    display_cols = ['run_id'] + metric_cols
                    if len(display_cols) > 10:  # Limit columns for display
                        display_cols = ['run_id'] + metric_cols[:8]
                    
                    # Create a simplified view
                    summary_df = runs[display_cols].copy()
                    summary_df.columns = [col.replace('metrics.', '').replace('params.', '') for col in summary_df.columns]
                    
                    st.dataframe(summary_df, use_container_width=True)
                    
                    # Display best run
                    if 'metrics.f1_score' in runs.columns:
                        best_run_idx = runs['metrics.f1_score'].idxmax()
                        best_run = runs.loc[best_run_idx]
                        st.metric("Best F1-Score", f"{best_run['metrics.f1_score']:.4f}")
                    elif 'metrics.rmse' in runs.columns:
                        best_run_idx = runs['metrics.rmse'].idxmin()
                        best_run = runs.loc[best_run_idx]
                        st.metric("Best RMSE", f"{best_run['metrics.rmse']:.2f}")
                        
                else:
                    st.info("No runs found for this experiment")
                    
        except Exception as e:
            st.error(f"Error displaying experiment results: {str(e)}")
    
    def get_best_model(self, experiment_name, metric_name, maximize=True):
        """Get the best model from an experiment based on a metric"""
        try:
            if self.client is None:
                return None
                
            experiment = self.client.get_experiment_by_name(experiment_name)
            if experiment is None:
                return None
                
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            
            if runs.empty:
                return None
            
            if maximize:
                best_run_idx = runs[f'metrics.{metric_name}'].idxmax()
            else:
                best_run_idx = runs[f'metrics.{metric_name}'].idxmin()
                
            best_run = runs.loc[best_run_idx]
            return best_run
            
        except Exception as e:
            st.error(f"Error getting best model: {str(e)}")
            return None