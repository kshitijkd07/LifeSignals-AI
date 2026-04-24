"""
Synthetic Neurological Dataset Generator
Creates realistic oculomotor profiles for different neurological conditions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import os

class SyntheticDatasetGenerator:
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
        
        # Define neurological condition parameters based on literature
        self.condition_params = {
            'healthy': {
                'blink_rate': {'mean': 15.0, 'std': 3.0},
                'avg_fixation_duration': {'mean': 0.3, 'std': 0.1},
                'fixation_stability': {'mean': 0.8, 'std': 0.1},
                'saccade_velocity_mean': {'mean': 50.0, 'std': 15.0},
                'saccade_velocity_std': {'mean': 20.0, 'std': 8.0},
                'gaze_drift_variance': {'mean': 500.0, 'std': 200.0},
                'attention_variance': {'mean': 3000.0, 'std': 1000.0},
                'microsaccade_rate': {'mean': 2.0, 'std': 0.5}
            },
            'parkinson': {
                'blink_rate': {'mean': 8.0, 'std': 2.5},  # Reduced blink rate
                'avg_fixation_duration': {'mean': 0.4, 'std': 0.15},  # Longer fixations
                'fixation_stability': {'mean': 0.6, 'std': 0.15},  # Less stable
                'saccade_velocity_mean': {'mean': 35.0, 'std': 12.0},  # Slower saccades
                'saccade_velocity_std': {'mean': 25.0, 'std': 10.0},  # More variable
                'gaze_drift_variance': {'mean': 800.0, 'std': 300.0},  # More drift
                'attention_variance': {'mean': 4500.0, 'std': 1500.0},  # Less focused
                'microsaccade_rate': {'mean': 1.2, 'std': 0.4}  # Reduced microsaccades
            },
            'adhd': {
                'blink_rate': {'mean': 20.0, 'std': 4.0},  # Increased blink rate
                'avg_fixation_duration': {'mean': 0.2, 'std': 0.08},  # Shorter fixations
                'fixation_stability': {'mean': 0.5, 'std': 0.2},  # Less stable
                'saccade_velocity_mean': {'mean': 65.0, 'std': 20.0},  # Faster saccades
                'saccade_velocity_std': {'mean': 30.0, 'std': 12.0},  # More variable
                'gaze_drift_variance': {'mean': 1200.0, 'std': 400.0},  # High drift
                'attention_variance': {'mean': 6000.0, 'std': 2000.0},  # Poor attention
                'microsaccade_rate': {'mean': 3.5, 'std': 1.0}  # Increased microsaccades
            },
            'alzheimer': {
                'blink_rate': {'mean': 12.0, 'std': 3.5},  # Slightly reduced
                'avg_fixation_duration': {'mean': 0.5, 'std': 0.2},  # Much longer fixations
                'fixation_stability': {'mean': 0.4, 'std': 0.2},  # Poor stability
                'saccade_velocity_mean': {'mean': 30.0, 'std': 10.0},  # Slow saccades
                'saccade_velocity_std': {'mean': 35.0, 'std': 15.0},  # High variability
                'gaze_drift_variance': {'mean': 1500.0, 'std': 500.0},  # High drift
                'attention_variance': {'mean': 7000.0, 'std': 2500.0},  # Poor attention
                'microsaccade_rate': {'mean': 0.8, 'std': 0.3}  # Reduced microsaccades
            }
        }
        
        self.feature_names = [
            'blink_rate', 'avg_fixation_duration', 'fixation_stability',
            'saccade_velocity_mean', 'saccade_velocity_std', 'gaze_drift_variance',
            'attention_variance', 'microsaccade_rate'
        ]
    
    def generate_sample(self, condition: str) -> np.ndarray:
        """Generate a single sample for a given condition"""
        if condition not in self.condition_params:
            raise ValueError(f"Unknown condition: {condition}")
        
        params = self.condition_params[condition]
        sample = []
        
        for feature in self.feature_names:
            if feature in params:
                mean = params[feature]['mean']
                std = params[feature]['std']
                value = np.random.normal(mean, std)
                
                # Apply realistic constraints
                if feature == 'blink_rate':
                    value = max(0, value)  # Non-negative
                elif feature in ['avg_fixation_duration', 'fixation_stability']:
                    value = max(0, min(1, value))  # Between 0 and 1
                elif 'variance' in feature:
                    value = max(0, value)  # Non-negative
                elif feature == 'microsaccade_rate':
                    value = max(0, value)  # Non-negative
                
                sample.append(value)
            else:
                sample.append(0.0)
        
        return np.array(sample)
    
    def generate_dataset(self, samples_per_condition: int = 1000) -> Tuple[pd.DataFrame, np.ndarray]:
        """Generate complete synthetic dataset"""
        all_samples = []
        all_labels = []
        
        # Generate samples for each condition
        for condition in self.condition_params.keys():
            for _ in range(samples_per_condition):
                sample = self.generate_sample(condition)
                all_samples.append(sample)
                all_labels.append(condition)
        
        # Create DataFrame
        df = pd.DataFrame(all_samples, columns=self.feature_names)
        df['condition'] = all_labels
        
        # Create binary labels (healthy vs abnormal)
        binary_labels = np.array([0 if label == 'healthy' else 1 for label in all_labels])
        
        # Create multi-class labels
        label_mapping = {'healthy': 0, 'parkinson': 1, 'adhd': 2, 'alzheimer': 3}
        multiclass_labels = np.array([label_mapping[label] for label in all_labels])
        
        return df, binary_labels, multiclass_labels
    
    def add_noise_and_outliers(self, df: pd.DataFrame, noise_level: float = 0.1, 
                              outlier_fraction: float = 0.05) -> pd.DataFrame:
        """Add realistic noise and outliers to the dataset"""
        df_noisy = df.copy()
        
        # Add Gaussian noise
        for feature in self.feature_names:
            if feature in df_noisy.columns:
                noise = np.random.normal(0, noise_level * df_noisy[feature].std(), len(df_noisy))
                df_noisy[feature] += noise
        
        # Add outliers
        n_outliers = int(len(df_noisy) * outlier_fraction)
        outlier_indices = np.random.choice(len(df_noisy), n_outliers, replace=False)
        
        for idx in outlier_indices:
            # Randomly select a feature to make outlier
            feature = np.random.choice(self.feature_names)
            if feature in df_noisy.columns:
                # Make it an outlier (3-5 standard deviations away)
                direction = np.random.choice([-1, 1])
                outlier_magnitude = np.random.uniform(3, 5)
                df_noisy.loc[idx, feature] += direction * outlier_magnitude * df_noisy[feature].std()
        
        return df_noisy
    
    def visualize_dataset(self, df: pd.DataFrame, save_path: str = None):
        """Create visualizations of the synthetic dataset"""
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        fig.suptitle('Synthetic Neurological Dataset - Feature Distributions', fontsize=16)
        
        # Plot distributions for each feature
        for i, feature in enumerate(self.feature_names):
            row = i // 3
            col = i % 3
            
            if row < 3 and col < 3:
                ax = axes[row, col]
                
                # Box plot by condition
                sns.boxplot(data=df, x='condition', y=feature, ax=ax)
                ax.set_title(f'{feature.replace("_", " ").title()}')
                ax.tick_params(axis='x', rotation=45)
        
        # Remove empty subplot
        if len(self.feature_names) < 9:
            fig.delaxes(axes[2, 2])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        correlation_matrix = df[self.feature_names].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f')
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        
        if save_path:
            correlation_path = save_path.replace('.png', '_correlation.png')
            plt.savefig(correlation_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        # Create PCA visualization
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        # Prepare data
        X = df[self.feature_names].values
        y = df['condition'].values
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Apply PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Plot PCA
        plt.figure(figsize=(10, 8))
        colors = ['blue', 'red', 'green', 'orange']
        conditions = ['healthy', 'parkinson', 'adhd', 'alzheimer']
        
        for i, condition in enumerate(conditions):
            mask = y == condition
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       c=colors[i], label=condition, alpha=0.6)
        
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title('PCA Visualization of Neurological Conditions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            pca_path = save_path.replace('.png', '_pca.png')
            plt.savefig(pca_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_dataset(self, df: pd.DataFrame, binary_labels: np.ndarray, 
                    multiclass_labels: np.ndarray, filepath: str = 'dataset.csv'):
        """Save the generated dataset to CSV"""
        # Add labels to dataframe
        df_save = df.copy()
        df_save['binary_label'] = binary_labels
        df_save['multiclass_label'] = multiclass_labels
        
        # Save to CSV
        df_save.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")
        
        # Print dataset statistics
        print("\nDataset Statistics:")
        print(f"Total samples: {len(df_save)}")
        print(f"Features: {len(self.feature_names)}")
        print("\nCondition distribution:")
        print(df_save['condition'].value_counts())
        print("\nBinary label distribution:")
        print(f"Healthy: {sum(binary_labels == 0)}")
        print(f"Abnormal: {sum(binary_labels == 1)}")
    
    def generate_and_save_complete_dataset(self, samples_per_condition: int = 1000,
                                         output_dir: str = 'dataset'):
        """Generate and save complete dataset with visualizations"""
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate dataset
        print("Generating synthetic neurological dataset...")
        df, binary_labels, multiclass_labels = self.generate_dataset(samples_per_condition)
        
        # Add noise and outliers for realism
        df_noisy = self.add_noise_and_outliers(df)
        
        # Save dataset
        dataset_path = os.path.join(output_dir, 'dataset.csv')
        self.save_dataset(df_noisy, binary_labels, multiclass_labels, dataset_path)
        
        # Create visualizations
        print("Creating visualizations...")
        viz_path = os.path.join(output_dir, 'dataset_visualization.png')
        self.visualize_dataset(df_noisy, viz_path)
        
        print(f"Dataset generation complete! Files saved in {output_dir}/")
        
        return df_noisy, binary_labels, multiclass_labels

def main():
    """Main function to generate dataset"""
    generator = SyntheticDatasetGenerator()
    df, binary_labels, multiclass_labels = generator.generate_and_save_complete_dataset(
        samples_per_condition=1000
    )

if __name__ == "__main__":
    main()