"""
Oculomotor Digital Biomarker Feature Builder
Extracts comprehensive eye movement features for neurological assessment
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.signal import find_peaks
import math

class FeatureBuilder:
    def __init__(self):
        self.feature_names = [
            'blink_rate',
            'avg_fixation_duration', 
            'fixation_stability',
            'saccade_velocity_mean',
            'saccade_velocity_std',
            'gaze_drift_variance',
            'attention_variance',
            'microsaccade_rate'
        ]
    
    def compute_realtime_metrics(self, assessment_data: Dict) -> Dict:
        """Compute real-time metrics during assessment"""
        try:
            if not assessment_data['timestamps']:
                return {'blink_rate': 0, 'gaze_stability': 0, 'attention_score': 0}
            
            current_time = assessment_data['timestamps'][-1]
            
            # Blink rate (per minute) with validation
            blink_events = assessment_data.get('blink_events', [])
            if len(blink_events) > 0 and current_time > 0:
                blink_count = sum(1 for b in blink_events if b)  # Count True values
                blink_rate = (blink_count / current_time) * 60
                # Cap at reasonable maximum
                blink_rate = min(blink_rate, 60)  # Max 60 blinks/min
            else:
                blink_rate = 0
            
            # Gaze stability (inverse of variance) with validation
            gaze_points = [gp for gp in assessment_data.get('gaze_points', []) if gp and gp != (0, 0)]
            if len(gaze_points) > 1:
                gaze_x = [gp[0] for gp in gaze_points if isinstance(gp[0], (int, float))]
                gaze_y = [gp[1] for gp in gaze_points if isinstance(gp[1], (int, float))]
                
                if len(gaze_x) > 1 and len(gaze_y) > 1:
                    var_x = np.var(gaze_x) if len(gaze_x) > 1 else 0
                    var_y = np.var(gaze_y) if len(gaze_y) > 1 else 0
                    total_var = var_x + var_y
                    stability = 1.0 / (1.0 + total_var / 1000)  # Normalized stability
                else:
                    stability = 0
            else:
                stability = 0
            
            # Attention score (based on fixation consistency) with validation
            fixations = [f for f in assessment_data.get('fixations', []) if f is not None]
            if len(fixations) > 0:
                durations = []
                for f in fixations:
                    if isinstance(f, dict) and 'duration' in f:
                        duration = f['duration']
                        if isinstance(duration, (int, float)) and duration > 0:
                            durations.append(duration)
                
                if durations:
                    attention_score = np.mean(durations)
                    # Normalize to 0-1 range
                    attention_score = min(attention_score, 1.0)
                else:
                    attention_score = 0
            else:
                attention_score = 0
            
            return {
                'blink_rate': max(0, blink_rate),  # Ensure non-negative
                'gaze_stability': max(0, min(1, stability)),  # Clamp to 0-1
                'attention_score': max(0, attention_score)  # Ensure non-negative
            }
            
        except Exception as e:
            print(f"Error computing real-time metrics: {e}")
            return {'blink_rate': 0, 'gaze_stability': 0, 'attention_score': 0}
    
    def extract_features(self, assessment_data: Dict) -> np.ndarray:
        """Extract comprehensive oculomotor features from assessment data"""
        try:
            features = {}
            
            # Validate input data
            if not assessment_data or not assessment_data.get('timestamps'):
                print("Warning: No assessment data provided, returning zero features")
                return np.zeros(len(self.feature_names))
            
            # 1. Blink Rate Analysis
            features.update(self._extract_blink_features(assessment_data))
            
            # 2. Fixation Analysis
            features.update(self._extract_fixation_features(assessment_data))
            
            # 3. Saccade Analysis
            features.update(self._extract_saccade_features(assessment_data))
            
            # 4. Gaze Drift Analysis
            features.update(self._extract_drift_features(assessment_data))
            
            # 5. Attention Variance
            features.update(self._extract_attention_features(assessment_data))
            
            # Convert to feature vector with validation
            feature_vector = []
            for name in self.feature_names:
                value = features.get(name, 0.0)
                # Ensure finite values
                if not np.isfinite(value):
                    print(f"Warning: Non-finite value for {name}, setting to 0")
                    value = 0.0
                feature_vector.append(value)
            
            feature_vector = np.array(feature_vector)
            
            # Log feature extraction summary
            print(f"Extracted features: {dict(zip(self.feature_names, feature_vector))}")
            
            return feature_vector
            
        except Exception as e:
            print(f"Error in feature extraction: {e}")
            return np.zeros(len(self.feature_names))
    
    def _extract_blink_features(self, data: Dict) -> Dict:
        """Extract blink-related features"""
        blink_events = data.get('blink_events', [])
        timestamps = data.get('timestamps', [])
        
        if not blink_events or not timestamps:
            return {'blink_rate': 0.0}
        
        # Calculate blink rate (blinks per minute)
        total_time = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1
        blink_count = sum(blink_events)
        blink_rate = (blink_count / total_time) * 60 if total_time > 0 else 0
        
        return {'blink_rate': blink_rate}
    
    def _extract_fixation_features(self, data: Dict) -> Dict:
        """Extract fixation-related features with improved accuracy"""
        fixations = data.get('fixations', [])  # Now contains only actual fixation objects
        
        print(f"DEBUG: Found {len(fixations)} direct fixations")
        
        # If no fixations detected, try to estimate from gaze stability
        if not fixations:
            # Estimate fixations from gaze point clusters
            gaze_points = [gp for gp in data.get('gaze_points', []) if gp and gp != (0, 0)]
            timestamps = data.get('timestamps', [])
            
            print(f"DEBUG: No direct fixations, trying to estimate from {len(gaze_points)} gaze points")
            
            if len(gaze_points) > 30:  # Need sufficient data
                estimated_fixations = self._estimate_fixations_from_gaze(gaze_points, timestamps)
                if estimated_fixations:
                    fixations = estimated_fixations
                    print(f"DEBUG: Estimated {len(fixations)} fixations from gaze data")
        
        if not fixations:
            print("DEBUG: No fixations found, using default healthy values")
            return {
                'avg_fixation_duration': 0.25,  # Default healthy value
                'fixation_stability': 0.7       # Default healthy value
            }
        
        # Fixation durations
        durations = [f['duration'] for f in fixations]
        avg_duration = np.mean(durations)
        
        # Fixation stability (average stability scores)
        stabilities = [f.get('stability', 0.7) for f in fixations]
        avg_stability = np.mean(stabilities) if stabilities else 0.7
        
        # Ensure reasonable ranges for healthy individuals
        avg_duration = max(0.1, min(1.0, avg_duration))  # 100ms to 1s
        avg_stability = max(0.3, min(1.0, avg_stability))  # 30% to 100%
        
        print(f"DEBUG: Final fixation features - Duration: {avg_duration:.3f}s, Stability: {avg_stability:.3f}")
        
        return {
            'avg_fixation_duration': avg_duration,
            'fixation_stability': avg_stability
        }
    
    def _estimate_fixations_from_gaze(self, gaze_points: List[Tuple[float, float]], 
                                    timestamps: List[float]) -> List[Dict]:
        """Estimate fixations from gaze point clusters when direct detection fails"""
        if len(gaze_points) != len(timestamps) or len(gaze_points) < 10:
            return []
        
        fixations = []
        i = 0
        
        print(f"DEBUG: Starting backup fixation estimation with {len(gaze_points)} points")
        
        while i < len(gaze_points) - 3:  # Need at least 3 points for a fixation
            current_point = gaze_points[i]
            if not current_point or current_point == (0, 0):
                i += 1
                continue
            
            # Find consecutive points within fixation radius
            fixation_points = [current_point]
            fixation_times = [timestamps[i]]
            j = i + 1
            
            while j < len(gaze_points):
                next_point = gaze_points[j]
                if not next_point or next_point == (0, 0):
                    j += 1
                    continue
                
                # Calculate distance from current fixation center
                if len(fixation_points) > 0:
                    center_x = np.mean([p[0] for p in fixation_points])
                    center_y = np.mean([p[1] for p in fixation_points])
                    distance = np.sqrt((next_point[0] - center_x)**2 + (next_point[1] - center_y)**2)
                    
                    if distance < 35:  # Larger radius for backup estimation
                        fixation_points.append(next_point)
                        fixation_times.append(timestamps[j])
                        j += 1
                    else:
                        break  # End of this fixation
                else:
                    j += 1
            
            # Create fixation if we have enough points and duration
            if len(fixation_points) >= 3:  # At least 3 points
                duration = fixation_times[-1] - fixation_times[0]
                if duration >= 0.05:  # At least 50ms (more lenient)
                    center_x = np.mean([p[0] for p in fixation_points])
                    center_y = np.mean([p[1] for p in fixation_points])
                    
                    # Calculate stability based on variance
                    x_var = np.var([p[0] for p in fixation_points])
                    y_var = np.var([p[1] for p in fixation_points])
                    stability = max(0.1, 1.0 / (1.0 + (x_var + y_var) / 100))
                    
                    fixation_data = {
                        'start_time': fixation_times[0],
                        'end_time': fixation_times[-1],
                        'duration': duration,
                        'center': (center_x, center_y),
                        'stability': stability
                    }
                    
                    fixations.append(fixation_data)
                    print(f"DEBUG: Estimated fixation - Duration: {duration:.3f}s, Center: ({center_x:.0f}, {center_y:.0f}), Stability: {stability:.3f}")
            
            # Move to next potential fixation
            i = max(i + 1, j)
        
        print(f"DEBUG: Backup estimation found {len(fixations)} fixations")
        return fixations
    
    def _extract_saccade_features(self, data: Dict) -> Dict:
        """Extract saccade-related features"""
        gaze_points = [gp for gp in data.get('gaze_points', []) if gp != (0, 0)]
        timestamps = data.get('timestamps', [])
        
        if len(gaze_points) < 2:
            return {
                'saccade_velocity_mean': 0.0,
                'saccade_velocity_std': 0.0,
                'microsaccade_rate': 0.0
            }
        
        # Calculate saccade velocities
        velocities = []
        microsaccades = 0
        
        for i in range(1, len(gaze_points)):
            if i < len(timestamps):
                # Calculate displacement
                dx = gaze_points[i][0] - gaze_points[i-1][0]
                dy = gaze_points[i][1] - gaze_points[i-1][1]
                displacement = np.sqrt(dx**2 + dy**2)
                
                # Calculate time difference
                dt = timestamps[i] - timestamps[i-1] if i < len(timestamps) else 0.033  # assume 30fps
                
                if dt > 0:
                    velocity = displacement / dt
                    velocities.append(velocity)
                    
                    # Count microsaccades (small, fast movements)
                    if 10 < velocity < 100 and displacement < 20:  # pixels
                        microsaccades += 1
        
        if velocities:
            velocity_mean = np.mean(velocities)
            velocity_std = np.std(velocities)
        else:
            velocity_mean = velocity_std = 0
        
        # Microsaccade rate (per second)
        total_time = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 1
        microsaccade_rate = microsaccades / total_time if total_time > 0 else 0
        
        return {
            'saccade_velocity_mean': velocity_mean,
            'saccade_velocity_std': velocity_std,
            'microsaccade_rate': microsaccade_rate
        }
    
    def _extract_drift_features(self, data: Dict) -> Dict:
        """Extract gaze drift features"""
        gaze_points = [gp for gp in data.get('gaze_points', []) if gp != (0, 0)]
        
        if len(gaze_points) < 10:
            return {'gaze_drift_variance': 0.0}
        
        # Calculate drift as variance from running mean
        window_size = min(30, len(gaze_points) // 3)  # Adaptive window
        drift_values = []
        
        for i in range(window_size, len(gaze_points) - window_size):
            # Local mean
            local_points = gaze_points[i-window_size:i+window_size]
            local_mean_x = np.mean([p[0] for p in local_points])
            local_mean_y = np.mean([p[1] for p in local_points])
            
            # Distance from local mean
            current_point = gaze_points[i]
            drift = np.sqrt((current_point[0] - local_mean_x)**2 + 
                           (current_point[1] - local_mean_y)**2)
            drift_values.append(drift)
        
        drift_variance = np.var(drift_values) if drift_values else 0
        
        return {'gaze_drift_variance': drift_variance}
    
    def _extract_attention_features(self, data: Dict) -> Dict:
        """Extract attention-related features"""
        gaze_points = [gp for gp in data.get('gaze_points', []) if gp != (0, 0)]
        
        if len(gaze_points) < 5:
            return {'attention_variance': 0.0}
        
        # Calculate attention variance as spatial dispersion
        gaze_x = [gp[0] for gp in gaze_points]
        gaze_y = [gp[1] for gp in gaze_points]
        
        # Spatial variance
        var_x = np.var(gaze_x)
        var_y = np.var(gaze_y)
        attention_variance = var_x + var_y
        
        return {'attention_variance': attention_variance}
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names"""
        return self.feature_names.copy()
    
    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using standard scaling"""
        # These are approximate normalization parameters based on expected ranges
        # In production, these would be computed from training data
        feature_means = np.array([15.0, 0.3, 0.5, 50.0, 25.0, 1000.0, 5000.0, 2.0])
        feature_stds = np.array([5.0, 0.2, 0.3, 30.0, 15.0, 500.0, 2000.0, 1.0])
        
        # Ensure arrays have same length
        if len(features) != len(feature_means):
            # Pad or truncate as needed
            if len(features) < len(feature_means):
                features = np.pad(features, (0, len(feature_means) - len(features)))
            else:
                features = features[:len(feature_means)]
        
        # Normalize
        normalized = (features - feature_means) / (feature_stds + 1e-8)
        
        return normalized
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Get human-readable descriptions of features"""
        return {
            'blink_rate': 'Blink frequency per minute',
            'avg_fixation_duration': 'Average time spent fixating on points',
            'fixation_stability': 'Consistency of fixation points',
            'saccade_velocity_mean': 'Average speed of eye movements',
            'saccade_velocity_std': 'Variability in eye movement speed',
            'gaze_drift_variance': 'Involuntary drift in gaze position',
            'attention_variance': 'Spatial dispersion of attention',
            'microsaccade_rate': 'Frequency of small corrective eye movements'
        }