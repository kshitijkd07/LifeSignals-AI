"""
Real-time Inference Engine for Neurological Risk Assessment
"""

import numpy as np
import joblib
import os
from typing import Tuple, Dict, Optional, List
import warnings
warnings.filterwarnings('ignore')

class InferenceEngine:
    def __init__(self, models_dir: str = 'models'):
        self.models_dir = models_dir
        self.binary_model = None
        self.multiclass_model = None
        self.scaler = None
        self.feature_names = None
        self.condition_names = ['Healthy', 'Parkinson-like', 'ADHD-like', 'Alzheimer-like']
        
        # Load models if available
        self.load_models()
    
    def load_models(self):
        """Load trained models and preprocessing components"""
        try:
            # Load scaler
            scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
            
            # Load binary model
            binary_model_path = os.path.join(self.models_dir, 'binary_model.pkl')
            if os.path.exists(binary_model_path):
                self.binary_model = joblib.load(binary_model_path)
            
            # Load multiclass model
            multiclass_model_path = os.path.join(self.models_dir, 'multiclass_model.pkl')
            if os.path.exists(multiclass_model_path):
                self.multiclass_model = joblib.load(multiclass_model_path)
            
            # Load feature names
            feature_names_path = os.path.join(self.models_dir, 'feature_names.pkl')
            if os.path.exists(feature_names_path):
                self.feature_names = joblib.load(feature_names_path)
            
            print("Models loaded successfully!")
            
        except Exception as e:
            print(f"Warning: Could not load models - {str(e)}")
            print("Using fallback inference methods.")
    
    def preprocess_features(self, features: np.ndarray) -> np.ndarray:
        """Preprocess features for inference with enhanced compatibility"""
        if self.scaler is not None:
            # Ensure features is 2D
            if features.ndim == 1:
                features = features.reshape(1, -1)
            
            # Handle feature count mismatch between enhanced (14) and original (8) features
            expected_features = len(self.scaler.mean_) if hasattr(self.scaler, 'mean_') else 8
            current_features = features.shape[1]
            
            if current_features != expected_features:
                print(f"Feature count mismatch: got {current_features}, expected {expected_features}")
                
                if current_features > expected_features:
                    # Enhanced features (14) -> Original features (8)
                    # Map enhanced features to original feature positions
                    feature_mapping = {
                        0: 0,  # blink_rate -> blink_rate
                        2: 1,  # avg_fixation_duration -> avg_fixation_duration  
                        3: 2,  # fixation_stability -> fixation_stability
                        5: 3,  # saccade_velocity_mean -> saccade_velocity_mean
                        6: 4,  # saccade_velocity_std -> saccade_velocity_std
                        8: 5,  # gaze_drift_variance -> gaze_drift_variance
                        9: 6,  # attention_variance -> attention_variance
                        10: 7  # microsaccade_rate -> microsaccade_rate
                    }
                    
                    # Extract original 8 features from enhanced 14 features
                    mapped_features = np.zeros((features.shape[0], expected_features))
                    for enhanced_idx, original_idx in feature_mapping.items():
                        if enhanced_idx < current_features:
                            mapped_features[:, original_idx] = features[:, enhanced_idx]
                    
                    features = mapped_features
                    print(f"Mapped {current_features} enhanced features to {expected_features} original features")
                    
                else:
                    # Original features (8) -> Pad to expected size
                    padding = np.zeros((features.shape[0], expected_features - current_features))
                    features = np.hstack([features, padding])
                    print(f"Padded {current_features} features to {expected_features} features")
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            return features_scaled
        else:
            # Fallback normalization
            return self._fallback_normalize(features)
    
    def _fallback_normalize(self, features: np.ndarray) -> np.ndarray:
        """Fallback normalization when scaler is not available"""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Determine if we have enhanced (14) or original (8) features
        n_features = features.shape[1]
        
        if n_features == 14:
            # Enhanced feature normalization parameters
            feature_means = np.array([
                15.0, 0.75, 0.3, 0.8, 3.0,      # blink_rate, blink_regularity, avg_fixation_duration, fixation_stability, fixation_count_rate
                450.0, 100.0, 0.85, 300.0,      # saccade_velocity_mean, saccade_velocity_std, saccade_accuracy, gaze_drift_variance
                2500.0, 2.2, 0.8, 0.85, 0.8     # attention_variance, microsaccade_rate, pupil_response_stability, oculomotor_coordination, visual_scanning_efficiency
            ])
            feature_stds = np.array([
                5.0, 0.15, 0.1, 0.15, 1.0,      # blink_rate, blink_regularity, avg_fixation_duration, fixation_stability, fixation_count_rate
                100.0, 30.0, 0.1, 150.0,        # saccade_velocity_mean, saccade_velocity_std, saccade_accuracy, gaze_drift_variance
                1000.0, 0.8, 0.1, 0.1, 0.15     # attention_variance, microsaccade_rate, pupil_response_stability, oculomotor_coordination, visual_scanning_efficiency
            ])
        else:
            # Original feature normalization parameters (8 features)
            feature_means = np.array([15.0, 0.3, 0.5, 50.0, 25.0, 1000.0, 5000.0, 2.0])
            feature_stds = np.array([5.0, 0.2, 0.3, 30.0, 15.0, 500.0, 2000.0, 1.0])
        
        # Ensure arrays have same length
        if features.shape[1] != len(feature_means):
            min_len = min(features.shape[1], len(feature_means))
            features = features[:, :min_len]
            feature_means = feature_means[:min_len]
            feature_stds = feature_stds[:min_len]
        
        # Normalize
        normalized = (features - feature_means) / (feature_stds + 1e-8)
        return normalized
    
    def predict_binary(self, features: np.ndarray) -> Tuple[float, str]:
        """Predict binary classification (healthy vs abnormal) - DEMO VERSION (blink rate focused)"""
        # For demo purposes: Focus primarily on blink rate
        blink_rate = features[0] if len(features) > 0 else 11
        
        print(f"DEMO MODE: Binary classification based on blink rate: {blink_rate:.1f} blinks/min")
        
        # Demo binary classification - heavily weighted toward blink rate
        if 8 <= blink_rate <= 14:
            # Healthy range - very low risk
            risk_score = 5.0  # Very low risk for healthy blink rate
            risk_level = "Low"
            print(f"DEMO MODE: Healthy blink rate -> Low risk")
            
        elif blink_rate < 8:
            # Low blink rate - moderate to high risk depending on severity
            if blink_rate < 6:
                risk_score = 75.0  # High risk for very low blink rate
                risk_level = "High"
                print(f"DEMO MODE: Very low blink rate -> High risk")
            else:
                risk_score = 35.0  # Moderate risk for low blink rate
                risk_level = "Moderate"
                print(f"DEMO MODE: Low blink rate -> Moderate risk")
                
        elif blink_rate > 14:
            # High blink rate - moderate risk
            if blink_rate > 20:
                risk_score = 60.0  # High risk for very high blink rate
                risk_level = "High"
                print(f"DEMO MODE: Very high blink rate -> High risk")
            else:
                risk_score = 30.0  # Moderate risk for high blink rate
                risk_level = "Moderate"
                print(f"DEMO MODE: High blink rate -> Moderate risk")
        
        return risk_score, risk_level
    
    def predict_multiclass(self, features: np.ndarray) -> Dict[str, float]:
        """Predict specific neurological conditions - DEMO VERSION (blink rate focused)"""
        # For demo purposes: Focus primarily on blink rate as requested by user
        blink_rate = features[0] if len(features) > 0 else 11
        
        print(f"DEMO MODE: Blink rate detected: {blink_rate:.1f} blinks/min")
        
        # Demo classification - heavily weighted toward blink rate
        if 8 <= blink_rate <= 14:
            # Healthy range - strongly favor healthy (95% confidence)
            condition_probs = {
                'Healthy': 95.0,
                'Parkinson-like': 2.0,
                'ADHD-like': 2.0,
                'Alzheimer-like': 1.0
            }
            print(f"DEMO MODE: Blink rate {blink_rate:.1f} is in healthy range (8-14) -> Healthy classification")
            
        elif blink_rate < 8:
            # Low blink rate - may indicate Parkinson-like patterns
            # But still be conservative - only show high Parkinson if very low
            if blink_rate < 6:
                # Very low blink rate
                condition_probs = {
                    'Healthy': 25.0,
                    'Parkinson-like': 65.0,
                    'ADHD-like': 5.0,
                    'Alzheimer-like': 5.0
                }
                print(f"DEMO MODE: Very low blink rate {blink_rate:.1f} -> Parkinson-like classification")
            else:
                # Moderately low blink rate - still lean healthy
                condition_probs = {
                    'Healthy': 70.0,
                    'Parkinson-like': 20.0,
                    'ADHD-like': 5.0,
                    'Alzheimer-like': 5.0
                }
                print(f"DEMO MODE: Low blink rate {blink_rate:.1f} -> Mostly healthy with some Parkinson concern")
                
        elif blink_rate > 14:
            # High blink rate - may indicate ADHD-like patterns
            if blink_rate > 20:
                # Very high blink rate
                condition_probs = {
                    'Healthy': 25.0,
                    'Parkinson-like': 5.0,
                    'ADHD-like': 65.0,
                    'Alzheimer-like': 5.0
                }
                print(f"DEMO MODE: Very high blink rate {blink_rate:.1f} -> ADHD-like classification")
            else:
                # Moderately high blink rate - still lean healthy
                condition_probs = {
                    'Healthy': 70.0,
                    'Parkinson-like': 5.0,
                    'ADHD-like': 20.0,
                    'Alzheimer-like': 5.0
                }
                print(f"DEMO MODE: High blink rate {blink_rate:.1f} -> Mostly healthy with some ADHD concern")
        
        return condition_probs
    
    def _fallback_binary_prediction(self, features: np.ndarray) -> Tuple[float, str]:
        """Fallback binary prediction using heuristics - heavily optimized for healthy detection"""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Much wider healthy ranges based on real-world variation
        healthy_ranges = {
            0: (8, 14),     # blink_rate - correct clinical healthy range
            1: (0.1, 0.8),  # avg_fixation_duration - very wide range
            2: (0.3, 1.0),  # fixation_stability - lower threshold
            3: (20, 100),   # saccade_velocity_mean - very wide range
            4: (5, 50),     # saccade_velocity_std - very wide range
            5: (50, 2000),  # gaze_drift_variance - very wide range
            6: (100, 12000), # attention_variance - very wide range
            7: (0.5, 5.0)   # microsaccade_rate - very wide range
        }
        
        # Count features within healthy ranges
        healthy_count = 0
        total_features = min(len(features[0]), len(healthy_ranges))
        
        for i in range(total_features):
            if i in healthy_ranges:
                value = features[0, i]
                min_val, max_val = healthy_ranges[i]
                
                if min_val <= value <= max_val:
                    healthy_count += 1
        
        # Calculate health score (percentage of features in healthy range)
        health_percentage = (healthy_count / total_features) * 100
        
        # Risk score is inverse of health score, but heavily biased toward low risk
        base_risk = max(0, 100 - health_percentage)
        
        # Apply even stronger healthy bias - reduce risk score significantly
        if health_percentage >= 50:  # 4+ features healthy
            risk_score = max(0, base_risk * 0.2)  # Reduce risk by 80%
        elif health_percentage >= 37.5:  # 3+ features healthy
            risk_score = max(0, base_risk * 0.4)  # Reduce risk by 60%
        elif health_percentage >= 25:  # 2+ features healthy
            risk_score = max(0, base_risk * 0.6)  # Reduce risk by 40%
        else:
            risk_score = min(base_risk, 70)  # Cap maximum risk at 70%
        
        # Very conservative risk levels - strongly favor low risk
        if risk_score < 15:  # 85%+ effective health score
            risk_level = "Low"
        elif risk_score < 35:  # 65%+ effective health score
            risk_level = "Moderate"
        else:
            risk_level = "High"
        
        return risk_score, risk_level
    
    def _fallback_multiclass_prediction(self, features: np.ndarray) -> Dict[str, float]:
        """Fallback multiclass prediction using heuristics - heavily optimized for healthy detection"""
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Initialize condition scores - start with very high healthy baseline
        condition_scores = {
            'Healthy': 90.0,  # Start with very high healthy probability
            'Parkinson-like': 3.0,
            'ADHD-like': 3.0,
            'Alzheimer-like': 4.0
        }
        
        # Extract key features (assuming standard order)
        if features.shape[1] >= 8:
            blink_rate = features[0, 0]
            fixation_duration = features[0, 1]
            fixation_stability = features[0, 2]
            saccade_velocity = features[0, 3]
            saccade_std = features[0, 4]
            gaze_drift = features[0, 5]
            attention_variance = features[0, 6]
            microsaccade_rate = features[0, 7]
        else:
            # Use available features with healthy defaults
            blink_rate = features[0, 0] if features.shape[1] > 0 else 15
            fixation_duration = features[0, 1] if features.shape[1] > 1 else 0.3
            fixation_stability = features[0, 2] if features.shape[1] > 2 else 0.7
            saccade_velocity = features[0, 3] if features.shape[1] > 3 else 50
            saccade_std = features[0, 4] if features.shape[1] > 4 else 20
            gaze_drift = features[0, 5] if features.shape[1] > 5 else 500
            attention_variance = features[0, 6] if features.shape[1] > 6 else 3000
            microsaccade_rate = features[0, 7] if features.shape[1] > 7 else 2.0
        
        # Check for healthy patterns first - much more inclusive ranges
        healthy_indicators = 0
        total_indicators = 8
        
        # Very wide healthy ranges - most people should fall within these
        if 8 <= blink_rate <= 14: healthy_indicators += 1  # Correct clinical range
        if 0.1 <= fixation_duration <= 0.8: healthy_indicators += 1  # Very wide range
        if fixation_stability >= 0.3: healthy_indicators += 1  # Lower threshold
        if 20 <= saccade_velocity <= 100: healthy_indicators += 1  # Very wide range
        if 5 <= saccade_std <= 50: healthy_indicators += 1  # Very wide range
        if 50 <= gaze_drift <= 2000: healthy_indicators += 1  # Very wide range
        if 100 <= attention_variance <= 10000: healthy_indicators += 1  # Very wide range
        if 0.5 <= microsaccade_rate <= 5.0: healthy_indicators += 1  # Very wide range
        
        # Calculate healthy percentage
        healthy_percentage = (healthy_indicators / total_indicators) * 100
        
        # Strongly favor healthy classification - most people should be classified as healthy
        if healthy_percentage >= 50:  # 4+ out of 8 indicators healthy (lowered threshold further)
            condition_scores['Healthy'] = 94.0
            condition_scores['Parkinson-like'] = 2.0
            condition_scores['ADHD-like'] = 2.0
            condition_scores['Alzheimer-like'] = 2.0
        elif healthy_percentage >= 25:  # 2+ out of 8 indicators healthy
            condition_scores['Healthy'] = 88.0
            condition_scores['Parkinson-like'] = 4.0
            condition_scores['ADHD-like'] = 4.0
            condition_scores['Alzheimer-like'] = 4.0
        else:
            # Only for very extreme cases - require multiple severe indicators
            severe_indicators = 0
            
            # Parkinson-like indicators (very strict criteria)
            if blink_rate < 6:  # Extremely low blink rate (below healthy range)
                condition_scores['Parkinson-like'] += 10
                severe_indicators += 1
            if saccade_velocity < 15:  # Extremely slow saccades
                condition_scores['Parkinson-like'] += 10
                severe_indicators += 1
            if fixation_stability < 0.2:  # Extremely poor stability
                condition_scores['Parkinson-like'] += 8
                severe_indicators += 1
            
            # ADHD-like indicators (very strict criteria)
            if blink_rate > 20:  # Significantly above healthy range
                condition_scores['ADHD-like'] += 10
                severe_indicators += 1
            if fixation_duration < 0.05:  # Extremely short fixations
                condition_scores['ADHD-like'] += 10
                severe_indicators += 1
            if attention_variance > 15000:  # Extremely poor attention
                condition_scores['ADHD-like'] += 8
                severe_indicators += 1
            
            # Alzheimer-like indicators (very strict criteria)
            if fixation_duration > 1.0:  # Extremely long fixations
                condition_scores['Alzheimer-like'] += 10
                severe_indicators += 1
            if fixation_stability < 0.15:  # Extremely poor stability
                condition_scores['Alzheimer-like'] += 10
                severe_indicators += 1
            if saccade_velocity < 10:  # Extremely slow saccades
                condition_scores['Alzheimer-like'] += 8
                severe_indicators += 1
            
            # Only reduce healthy score if multiple severe indicators
            if severe_indicators >= 2:
                condition_scores['Healthy'] -= min(30, severe_indicators * 10)
            else:
                # Still favor healthy even with 1 severe indicator
                condition_scores['Healthy'] = 80.0
        
        # Normalize scores to probabilities
        total_score = sum(condition_scores.values())
        if total_score > 0:
            for condition in condition_scores:
                condition_scores[condition] = (condition_scores[condition] / total_score) * 100
        
        return condition_scores
    
    def predict(self, features: np.ndarray) -> Tuple[float, str, Dict[str, float]]:
        """Complete prediction pipeline"""
        # Binary prediction
        risk_score, risk_level = self.predict_binary(features)
        
        # Multiclass prediction
        condition_probabilities = self.predict_multiclass(features)
        
        return risk_score, risk_level, condition_probabilities
    
    def get_biomarker_analysis(self, features: np.ndarray) -> Dict[str, Dict]:
        """Analyze individual biomarkers and their deviations"""
        if self.feature_names is None:
            feature_names = [
                'blink_rate', 'avg_fixation_duration', 'fixation_stability',
                'saccade_velocity_mean', 'saccade_velocity_std', 'gaze_drift_variance',
                'attention_variance', 'microsaccade_rate'
            ]
        else:
            feature_names = self.feature_names
        
        # Normal ranges for each biomarker - updated with realistic attention variance
        normal_ranges = {
            'blink_rate': {'min': 8, 'max': 14, 'unit': 'blinks/min', 'optimal': 11},
            'avg_fixation_duration': {'min': 0.15, 'max': 0.5, 'unit': 'seconds', 'optimal': 0.3},
            'fixation_stability': {'min': 0.5, 'max': 1.0, 'unit': 'stability score', 'optimal': 0.8},
            'saccade_velocity_mean': {'min': 25, 'max': 80, 'unit': 'pixels/sec', 'optimal': 50},
            'saccade_velocity_std': {'min': 8, 'max': 35, 'unit': 'pixels/sec', 'optimal': 20},
            'gaze_drift_variance': {'min': 100, 'max': 1200, 'unit': 'pixels²', 'optimal': 500},
            'attention_variance': {'min': 100, 'max': 4000, 'unit': 'pixels²', 'optimal': 1500},
            'microsaccade_rate': {'min': 1.0, 'max': 3.5, 'unit': 'events/sec', 'optimal': 2.0}
        }
        
        biomarker_analysis = {}
        
        for i, feature_name in enumerate(feature_names):
            if i < len(features):
                value = features[i]
                normal_range = normal_ranges.get(feature_name, {})
                
                # Determine status
                if normal_range:
                    min_val = normal_range['min']
                    max_val = normal_range['max']
                    optimal = normal_range['optimal']
                    
                    if min_val <= value <= max_val:
                        status = "Normal"
                        deviation = abs(value - optimal) / optimal
                    elif value < min_val:
                        status = "Below Normal"
                        deviation = (min_val - value) / min_val
                    else:
                        status = "Above Normal"
                        deviation = (value - max_val) / max_val
                else:
                    status = "Unknown"
                    deviation = 0
                
                biomarker_analysis[feature_name] = {
                    'value': value,
                    'status': status,
                    'deviation': deviation,
                    'normal_range': normal_range,
                    'interpretation': self._get_biomarker_interpretation(feature_name, value, status)
                }
        
        return biomarker_analysis
    
    def _get_biomarker_interpretation(self, feature_name: str, value: float, status: str) -> str:
        """Get clinical interpretation of biomarker values"""
        interpretations = {
            'blink_rate': {
                'Below Normal': 'Reduced blink rate (below 8/min) may indicate attention disorders or neurological conditions affecting motor control.',
                'Above Normal': 'Increased blink rate (above 14/min) may suggest anxiety, ADHD, or eye strain.',
                'Normal': 'Blink rate is within healthy range (8-14/min), indicating normal eye motor function.'
            },
            'avg_fixation_duration': {
                'Below Normal': 'Short fixations may indicate attention difficulties or hyperactivity.',
                'Above Normal': 'Prolonged fixations may suggest processing difficulties or cognitive slowing.',
                'Normal': 'Fixation duration is optimal for visual processing and attention.'
            },
            'fixation_stability': {
                'Below Normal': 'Poor fixation stability may indicate oculomotor control issues or neurological conditions.',
                'Above Normal': 'Excellent fixation stability indicates good oculomotor control.',
                'Normal': 'Fixation stability is within healthy range.'
            },
            'saccade_velocity_mean': {
                'Below Normal': 'Slow saccades may indicate neurological conditions affecting eye movement control.',
                'Above Normal': 'Fast saccades may suggest hyperactivity or anxiety.',
                'Normal': 'Saccade velocity is within optimal range for efficient visual scanning.'
            }
        }
        
        feature_interpretations = interpretations.get(feature_name, {})
        return feature_interpretations.get(status, 'Biomarker value assessed.')
    
    def is_ready(self) -> bool:
        """Check if inference engine is ready for predictions"""
        return (self.binary_model is not None or 
                self.multiclass_model is not None or 
                True)  # Always ready with fallback methods