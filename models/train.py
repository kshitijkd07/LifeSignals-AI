"""
ML Model Training Pipeline for Neurological Screening
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Tuple, Dict, Any

class NeuroModelTrainer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_names = [
            'blink_rate', 'avg_fixation_duration', 'fixation_stability',
            'saccade_velocity_mean', 'saccade_velocity_std', 'gaze_drift_variance',
            'attention_variance', 'microsaccade_rate'
        ]
    
    def load_data(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load dataset from CSV file"""
        df = pd.read_csv(filepath)
        
        # Extract features
        X = df[self.feature_names].values
        
        # Extract labels
        binary_labels = df['binary_label'].values
        multiclass_labels = df['multiclass_label'].values
        
        print(f"Loaded dataset: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Binary distribution: {np.bincount(binary_labels)}")
        print(f"Multiclass distribution: {np.bincount(multiclass_labels)}")
        
        return X, binary_labels, multiclass_labels
    
    def preprocess_data(self, X: np.ndarray) -> np.ndarray:
        """Preprocess features (scaling, normalization)"""
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled
    
    def train_binary_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train binary classifier (healthy vs abnormal)"""
        print("\nTraining binary classifier...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Train Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state
        )
        rf_model.fit(X_train, y_train)
        
        # Train XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=self.random_state
        )
        xgb_model.fit(X_train, y_train)
        
        # Evaluate models
        models = {'RandomForest': rf_model, 'XGBoost': xgb_model}
        results = {}
        
        for name, model in models.items():
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            accuracy = model.score(X_test, y_test)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_test': y_test,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"\n{name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"AUC Score: {auc_score:.4f}")
            print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Select best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['auc_score'])
        best_model = results[best_model_name]['model']
        
        print(f"\nBest binary model: {best_model_name}")
        
        self.models['binary'] = best_model
        return results
    
    def train_multiclass_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Train multiclass classifier (specific conditions)"""
        print("\nTraining multiclass classifier...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Train Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state
        )
        rf_model.fit(X_train, y_train)
        
        # Train XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            random_state=self.random_state
        )
        xgb_model.fit(X_train, y_train)
        
        # Evaluate models
        models = {'RandomForest': rf_model, 'XGBoost': xgb_model}
        results = {}
        
        for name, model in models.items():
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
            
            # Metrics
            accuracy = model.score(X_test, y_test)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_test': y_test,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"\n{name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Select best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_model = results[best_model_name]['model']
        
        print(f"\nBest multiclass model: {best_model_name}")
        
        self.models['multiclass'] = best_model
        return results
    
    def analyze_feature_importance(self, model, feature_names: list) -> Dict[str, float]:
        """Analyze and visualize feature importance"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance = dict(zip(feature_names, importances))
            
            # Sort by importance
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            print("\nFeature Importance:")
            for feature, importance in sorted_features:
                print(f"{feature}: {importance:.4f}")
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            features, importances = zip(*sorted_features)
            plt.barh(range(len(features)), importances)
            plt.yticks(range(len(features)), features)
            plt.xlabel('Feature Importance')
            plt.title('Feature Importance Analysis')
            plt.tight_layout()
            plt.show()
            
            return feature_importance
        
        return {}
    
    def plot_confusion_matrices(self, results: Dict[str, Any], task_type: str = 'binary'):
        """Plot confusion matrices for model evaluation"""
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (name, result) in enumerate(results.items()):
            y_test = result['y_test']
            y_pred = result['y_pred']
            
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues')
            axes[i].set_title(f'{name} - {task_type.title()} Classification')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.show()
    
    def save_models(self, output_dir: str = 'models'):
        """Save trained models and scaler"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save scaler
        scaler_path = os.path.join(output_dir, 'scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        
        # Save models
        for model_type, model in self.models.items():
            model_path = os.path.join(output_dir, f'{model_type}_model.pkl')
            joblib.dump(model, model_path)
            print(f"Saved {model_type} model to {model_path}")
        
        # Save feature names
        feature_names_path = os.path.join(output_dir, 'feature_names.pkl')
        joblib.dump(self.feature_names, feature_names_path)
        
        print(f"Models saved to {output_dir}/")
    
    def hyperparameter_tuning(self, X: np.ndarray, y: np.ndarray, model_type: str = 'binary'):
        """Perform hyperparameter tuning"""
        print(f"\nPerforming hyperparameter tuning for {model_type} classification...")
        
        if model_type == 'binary':
            # Random Forest parameters
            rf_params = {
                'n_estimators': [50, 100, 150],
                'max_depth': [8, 10, 12, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf_model = RandomForestClassifier(random_state=self.random_state)
            rf_grid = GridSearchCV(rf_model, rf_params, cv=3, scoring='roc_auc', n_jobs=-1)
            rf_grid.fit(X, y)
            
            print(f"Best RF parameters: {rf_grid.best_params_}")
            print(f"Best RF score: {rf_grid.best_score_:.4f}")
            
            return rf_grid.best_estimator_
        
        return None
    
    def train_complete_pipeline(self, dataset_path: str, output_dir: str = 'models'):
        """Complete training pipeline"""
        print("Starting complete ML training pipeline...")
        
        # Load data
        X, binary_labels, multiclass_labels = self.load_data(dataset_path)
        
        # Preprocess data
        X_scaled = self.preprocess_data(X)
        
        # Train binary classifier
        binary_results = self.train_binary_classifier(X_scaled, binary_labels)
        
        # Train multiclass classifier
        multiclass_results = self.train_multiclass_classifier(X_scaled, multiclass_labels)
        
        # Analyze feature importance
        if 'binary' in self.models:
            self.analyze_feature_importance(self.models['binary'], self.feature_names)
        
        # Plot confusion matrices
        self.plot_confusion_matrices(binary_results, 'binary')
        self.plot_confusion_matrices(multiclass_results, 'multiclass')
        
        # Save models
        self.save_models(output_dir)
        
        print("\nTraining pipeline completed successfully!")
        
        return binary_results, multiclass_results

def main():
    """Main training function"""
    trainer = NeuroModelTrainer()
    
    # Check if dataset exists
    dataset_path = 'dataset/dataset.csv'
    if not os.path.exists(dataset_path):
        print("Dataset not found. Generating synthetic dataset...")
        from dataset.synthetic_generator import SyntheticDatasetGenerator
        generator = SyntheticDatasetGenerator()
        generator.generate_and_save_complete_dataset()
    
    # Train models
    binary_results, multiclass_results = trainer.train_complete_pipeline(dataset_path)

if __name__ == "__main__":
    main()