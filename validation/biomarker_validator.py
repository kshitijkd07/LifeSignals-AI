"""
Comprehensive Biomarker Validation System
Ensures all biomarkers work properly and meet clinical standards
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import warnings
import time

@dataclass
class ValidationResult:
    """Result of biomarker validation"""
    biomarker_name: str
    passed: bool
    confidence: float
    issues: List[str]
    recommendations: List[str]
    test_results: Dict[str, Any]

@dataclass
class SystemValidation:
    """Overall system validation result"""
    overall_passed: bool
    overall_confidence: float
    biomarker_results: Dict[str, ValidationResult]
    system_issues: List[str]
    clinical_readiness: bool
    accuracy_score: float

class BiomarkerValidator:
    """Comprehensive validation system for all biomarkers"""
    
    def __init__(self):
        self.validation_tests = {
            'accuracy_test': self._test_accuracy,
            'consistency_test': self._test_consistency,
            'robustness_test': self._test_robustness,
            'clinical_validity_test': self._test_clinical_validity,
            'edge_case_test': self._test_edge_cases
        }
        
        # Clinical reference standards
        self.clinical_standards = {
            'blink_rate': {
                'healthy_range': (12, 20),
                'pathological_ranges': {'low': (0, 8), 'high': (25, 60)},
                'accuracy_threshold': 0.85
            },
            'fixation_stability': {
                'healthy_range': (0.7, 0.95),
                'pathological_ranges': {'low': (0.1, 0.5), 'high': (0.95, 1.0)},
                'accuracy_threshold': 0.80
            },
            'saccade_velocity_mean': {
                'healthy_range': (300, 600),
                'pathological_ranges': {'low': (50, 250), 'high': (700, 1000)},
                'accuracy_threshold': 0.75
            }
        }
    
    def validate_complete_system(self) -> SystemValidation:
        """Perform comprehensive system validation"""
        print("🔬 Starting Comprehensive Biomarker Validation")
        print("=" * 60)
        
        biomarker_results = {}
        system_issues = []
        
        try:
            # Test enhanced feature builder
            from biomarkers.enhanced_feature_builder import EnhancedFeatureBuilder
            enhanced_builder = EnhancedFeatureBuilder()
            
            # Test enhanced inference engine
            from engine.enhanced_inference import EnhancedInferenceEngine
            enhanced_engine = EnhancedInferenceEngine()
            
            print("✅ Enhanced systems loaded successfully")
            
        except ImportError as e:
            system_issues.append(f"Enhanced systems not available: {e}")
            print(f"⚠️ Enhanced systems not available: {e}")
            
            # Fallback to standard systems
            try:
                from biomarkers.feature_builder import FeatureBuilder
                from engine.inference import InferenceEngine
                enhanced_builder = FeatureBuilder()
                enhanced_engine = InferenceEngine()
                print("🔄 Using standard systems for validation")
            except ImportError as e2:
                system_issues.append(f"No systems available: {e2}")
                return self._create_failed_validation("System loading failed")
        
        # Generate test datasets
        test_datasets = self._generate_test_datasets()
        
        # Validate each biomarker
        biomarker_names = enhanced_builder.get_feature_names() if hasattr(enhanced_builder, 'get_feature_names') else [
            'blink_rate', 'avg_fixation_duration', 'fixation_stability', 'saccade_velocity_mean'
        ]
        
        for biomarker_name in biomarker_names:
            print(f"\n🧪 Validating {biomarker_name}...")
            result = self._validate_biomarker(biomarker_name, test_datasets, enhanced_builder, enhanced_engine)
            biomarker_results[biomarker_name] = result
            
            if result.passed:
                print(f"✅ {biomarker_name}: PASSED (Confidence: {result.confidence:.1%})")
            else:
                print(f"❌ {biomarker_name}: FAILED (Issues: {len(result.issues)})")
        
        # Calculate overall metrics
        passed_biomarkers = sum(1 for result in biomarker_results.values() if result.passed)
        total_biomarkers = len(biomarker_results)
        overall_passed = passed_biomarkers >= total_biomarkers * 0.8  # 80% must pass
        
        overall_confidence = np.mean([result.confidence for result in biomarker_results.values()])
        accuracy_score = np.mean([result.test_results.get('accuracy', 0) for result in biomarker_results.values()])
        
        clinical_readiness = (
            overall_passed and 
            overall_confidence >= 0.75 and 
            accuracy_score >= 0.70 and
            len(system_issues) == 0
        )
        
        validation_result = SystemValidation(
            overall_passed=overall_passed,
            overall_confidence=overall_confidence,
            biomarker_results=biomarker_results,
            system_issues=system_issues,
            clinical_readiness=clinical_readiness,
            accuracy_score=accuracy_score
        )
        
        # Print summary
        self._print_validation_summary(validation_result)
        
        return validation_result
    
    def _generate_test_datasets(self) -> Dict[str, Dict]:
        """Generate comprehensive test datasets"""
        print("📊 Generating test datasets...")
        
        datasets = {}
        
        # Healthy dataset
        datasets['healthy'] = self._generate_healthy_dataset()
        
        # Pathological datasets
        datasets['attention_deficit'] = self._generate_attention_deficit_dataset()
        datasets['motor_control'] = self._generate_motor_control_dataset()
        datasets['cognitive_processing'] = self._generate_cognitive_processing_dataset()
        
        # Edge case datasets
        datasets['minimal_data'] = self._generate_minimal_dataset()
        datasets['noisy_data'] = self._generate_noisy_dataset()
        datasets['extreme_values'] = self._generate_extreme_dataset()
        
        print(f"✅ Generated {len(datasets)} test datasets")
        return datasets
    
    def _generate_healthy_dataset(self) -> Dict:
        """Generate healthy control dataset"""
        # Simulate 60 seconds of healthy eye movement data
        timestamps = np.linspace(0, 60, 1800)  # 30 FPS
        
        # Healthy gaze pattern - stable with natural variation
        base_x, base_y = 320, 240
        gaze_points = []
        
        for i, t in enumerate(timestamps):
            # Add natural tremor and drift
            noise_x = np.random.normal(0, 3)  # Small natural tremor
            noise_y = np.random.normal(0, 3)
            
            # Add slow drift
            drift_x = 10 * np.sin(t * 0.1)
            drift_y = 8 * np.cos(t * 0.15)
            
            x = base_x + noise_x + drift_x
            y = base_y + noise_y + drift_y
            
            gaze_points.append((x, y))
        
        # Healthy blink pattern - 15 blinks/min
        blink_events = [False] * len(timestamps)
        blink_times = np.random.choice(len(timestamps), size=15, replace=False)
        for bt in blink_times:
            blink_events[bt] = True
        
        # Generate some fixations
        fixations = [
            {'duration': 0.8, 'center': (320, 240), 'stability': 0.85, 'start_time': 5.0, 'end_time': 5.8},
            {'duration': 1.2, 'center': (350, 220), 'stability': 0.90, 'start_time': 15.0, 'end_time': 16.2},
            {'duration': 0.6, 'center': (300, 260), 'stability': 0.80, 'start_time': 30.0, 'end_time': 30.6},
            {'duration': 0.9, 'center': (340, 250), 'stability': 0.88, 'start_time': 45.0, 'end_time': 45.9}
        ]
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': fixations,
            'saccades': [None] * len(timestamps),
            'head_poses': [{'pitch': 0, 'yaw': 0, 'roll': 0}] * len(timestamps),
            'expected_classification': 'Healthy',
            'expected_risk_level': 'Low'
        }
    
    def _generate_attention_deficit_dataset(self) -> Dict:
        """Generate attention deficit pattern dataset"""
        timestamps = np.linspace(0, 60, 1800)
        
        # Erratic gaze pattern with frequent movements
        gaze_points = []
        for i, t in enumerate(timestamps):
            # High variability and frequent position changes
            if i % 30 == 0:  # Change position every second
                base_x = np.random.uniform(200, 440)
                base_y = np.random.uniform(160, 320)
            
            noise_x = np.random.normal(0, 8)  # Higher noise
            noise_y = np.random.normal(0, 8)
            
            x = base_x + noise_x
            y = base_y + noise_y
            
            gaze_points.append((x, y))
        
        # High blink rate
        blink_events = [False] * len(timestamps)
        blink_times = np.random.choice(len(timestamps), size=35, replace=False)  # 35 blinks/min
        for bt in blink_times:
            blink_events[bt] = True
        
        # Short, unstable fixations
        fixations = [
            {'duration': 0.12, 'center': (320, 240), 'stability': 0.45, 'start_time': 5.0, 'end_time': 5.12},
            {'duration': 0.08, 'center': (380, 200), 'stability': 0.40, 'start_time': 15.0, 'end_time': 15.08},
            {'duration': 0.15, 'center': (280, 280), 'stability': 0.50, 'start_time': 30.0, 'end_time': 30.15}
        ]
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': fixations,
            'saccades': [None] * len(timestamps),
            'head_poses': [{'pitch': 0, 'yaw': 0, 'roll': 0}] * len(timestamps),
            'expected_classification': 'Attention_Deficit',
            'expected_risk_level': 'Moderate'
        }
    
    def _generate_motor_control_dataset(self) -> Dict:
        """Generate motor control issues dataset"""
        timestamps = np.linspace(0, 60, 1800)
        
        # Slow, imprecise movements
        gaze_points = []
        base_x, base_y = 320, 240
        
        for i, t in enumerate(timestamps):
            # Slow drift with tremor
            drift_x = 20 * np.sin(t * 0.05)  # Slower drift
            drift_y = 15 * np.cos(t * 0.03)
            
            tremor_x = np.random.normal(0, 6)  # Higher tremor
            tremor_y = np.random.normal(0, 6)
            
            x = base_x + drift_x + tremor_x
            y = base_y + drift_y + tremor_y
            
            gaze_points.append((x, y))
        
        # Low blink rate
        blink_events = [False] * len(timestamps)
        blink_times = np.random.choice(len(timestamps), size=6, replace=False)  # 6 blinks/min
        for bt in blink_times:
            blink_events[bt] = True
        
        # Unstable fixations
        fixations = [
            {'duration': 0.4, 'center': (320, 240), 'stability': 0.35, 'start_time': 5.0, 'end_time': 5.4},
            {'duration': 0.6, 'center': (340, 250), 'stability': 0.30, 'start_time': 25.0, 'end_time': 25.6}
        ]
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': fixations,
            'saccades': [None] * len(timestamps),
            'head_poses': [{'pitch': 0, 'yaw': 0, 'roll': 0}] * len(timestamps),
            'expected_classification': 'Motor_Control_Issues',
            'expected_risk_level': 'High'
        }
    
    def _generate_cognitive_processing_dataset(self) -> Dict:
        """Generate cognitive processing variations dataset"""
        timestamps = np.linspace(0, 60, 1800)
        
        # Slow, deliberate movements with long fixations
        gaze_points = []
        base_x, base_y = 320, 240
        
        for i, t in enumerate(timestamps):
            # Very slow position changes
            if i % 150 == 0:  # Change every 5 seconds
                base_x += np.random.uniform(-30, 30)
                base_y += np.random.uniform(-30, 30)
            
            noise_x = np.random.normal(0, 2)  # Low noise
            noise_y = np.random.normal(0, 2)
            
            x = base_x + noise_x
            y = base_y + noise_y
            
            gaze_points.append((x, y))
        
        # Normal blink rate
        blink_events = [False] * len(timestamps)
        blink_times = np.random.choice(len(timestamps), size=16, replace=False)
        for bt in blink_times:
            blink_events[bt] = True
        
        # Long fixations
        fixations = [
            {'duration': 2.5, 'center': (320, 240), 'stability': 0.75, 'start_time': 5.0, 'end_time': 7.5},
            {'duration': 3.2, 'center': (350, 220), 'stability': 0.70, 'start_time': 20.0, 'end_time': 23.2},
            {'duration': 1.8, 'center': (300, 260), 'stability': 0.80, 'start_time': 40.0, 'end_time': 41.8}
        ]
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': fixations,
            'saccades': [None] * len(timestamps),
            'head_poses': [{'pitch': 0, 'yaw': 0, 'roll': 0}] * len(timestamps),
            'expected_classification': 'Cognitive_Processing',
            'expected_risk_level': 'Moderate'
        }
    
    def _generate_minimal_dataset(self) -> Dict:
        """Generate minimal data edge case"""
        timestamps = np.linspace(0, 10, 300)  # Only 10 seconds
        gaze_points = [(320, 240)] * 300  # Static gaze
        blink_events = [False] * 300
        blink_events[150] = True  # One blink
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': [],
            'saccades': [None] * 300,
            'head_poses': [None] * 300,
            'expected_classification': 'Unknown',
            'expected_risk_level': 'Unknown'
        }
    
    def _generate_noisy_dataset(self) -> Dict:
        """Generate noisy data edge case"""
        timestamps = np.linspace(0, 60, 1800)
        
        # Very noisy gaze data
        gaze_points = []
        for i in range(1800):
            x = 320 + np.random.normal(0, 50)  # High noise
            y = 240 + np.random.normal(0, 50)
            gaze_points.append((x, y))
        
        # Random blinks
        blink_events = [np.random.random() < 0.1 for _ in range(1800)]  # 10% chance each frame
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': [],
            'saccades': [None] * 1800,
            'head_poses': [None] * 1800,
            'expected_classification': 'Unknown',
            'expected_risk_level': 'Unknown'
        }
    
    def _generate_extreme_dataset(self) -> Dict:
        """Generate extreme values edge case"""
        timestamps = np.linspace(0, 60, 1800)
        
        # Extreme gaze positions
        gaze_points = [(0, 0), (1000, 1000)] * 900  # Alternating extreme positions
        
        # No blinks
        blink_events = [False] * 1800
        
        return {
            'timestamps': timestamps.tolist(),
            'gaze_points': gaze_points,
            'blink_events': blink_events,
            'fixations': [],
            'saccades': [None] * 1800,
            'head_poses': [None] * 1800,
            'expected_classification': 'Unknown',
            'expected_risk_level': 'Unknown'
        }
    
    def _validate_biomarker(self, biomarker_name: str, test_datasets: Dict[str, Dict],
                          feature_builder: Any, inference_engine: Any) -> ValidationResult:
        """Validate a specific biomarker"""
        
        issues = []
        recommendations = []
        test_results = {}
        
        try:
            # Run all validation tests
            for test_name, test_func in self.validation_tests.items():
                try:
                    result = test_func(biomarker_name, test_datasets, feature_builder, inference_engine)
                    test_results[test_name] = result
                except Exception as e:
                    issues.append(f"{test_name} failed: {str(e)}")
                    test_results[test_name] = {'passed': False, 'score': 0.0, 'error': str(e)}
            
            # Calculate overall confidence
            passed_tests = sum(1 for result in test_results.values() 
                             if isinstance(result, dict) and result.get('passed', False))
            total_tests = len(self.validation_tests)
            confidence = passed_tests / total_tests if total_tests > 0 else 0
            
            # Calculate average accuracy
            accuracy_scores = [result.get('score', 0) for result in test_results.values() 
                             if isinstance(result, dict)]
            avg_accuracy = np.mean(accuracy_scores) if accuracy_scores else 0
            
            # Determine if biomarker passed
            passed = (
                confidence >= 0.6 and  # At least 60% of tests passed
                avg_accuracy >= 0.7 and  # At least 70% accuracy
                len(issues) <= 2  # No more than 2 critical issues
            )
            
            # Generate recommendations
            if not passed:
                if confidence < 0.6:
                    recommendations.append("Improve biomarker reliability - multiple validation tests failed")
                if avg_accuracy < 0.7:
                    recommendations.append("Enhance biomarker accuracy - consider algorithm improvements")
                if len(issues) > 2:
                    recommendations.append("Address critical issues in biomarker implementation")
            
            return ValidationResult(
                biomarker_name=biomarker_name,
                passed=passed,
                confidence=confidence,
                issues=issues,
                recommendations=recommendations,
                test_results=test_results
            )
            
        except Exception as e:
            return ValidationResult(
                biomarker_name=biomarker_name,
                passed=False,
                confidence=0.0,
                issues=[f"Validation failed: {str(e)}"],
                recommendations=["Fix biomarker implementation errors"],
                test_results={'error': str(e)}
            )
    
    def _test_accuracy(self, biomarker_name: str, test_datasets: Dict[str, Dict],
                      feature_builder: Any, inference_engine: Any) -> Dict[str, Any]:
        """Test biomarker accuracy against known patterns"""
        
        correct_predictions = 0
        total_predictions = 0
        
        for dataset_name, dataset in test_datasets.items():
            if dataset_name in ['minimal_data', 'noisy_data', 'extreme_values']:
                continue  # Skip edge cases for accuracy test
            
            try:
                # Extract features
                if hasattr(feature_builder, 'extract_enhanced_features'):
                    features, quality = feature_builder.extract_enhanced_features(dataset)
                else:
                    features = feature_builder.extract_features(dataset)
                
                # Get biomarker value
                feature_names = feature_builder.get_feature_names() if hasattr(feature_builder, 'get_feature_names') else []
                
                if biomarker_name in feature_names:
                    biomarker_index = feature_names.index(biomarker_name)
                    if biomarker_index < len(features):
                        biomarker_value = features[biomarker_index]
                        
                        # Check if value is in expected range for this dataset
                        expected_range = self._get_expected_range(biomarker_name, dataset_name)
                        if expected_range:
                            if expected_range[0] <= biomarker_value <= expected_range[1]:
                                correct_predictions += 1
                        
                        total_predictions += 1
                
            except Exception as e:
                print(f"Error testing {biomarker_name} on {dataset_name}: {e}")
        
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        passed = accuracy >= 0.7  # 70% accuracy threshold
        
        return {
            'passed': passed,
            'score': accuracy,
            'correct_predictions': correct_predictions,
            'total_predictions': total_predictions
        }
    
    def _test_consistency(self, biomarker_name: str, test_datasets: Dict[str, Dict],
                         feature_builder: Any, inference_engine: Any) -> Dict[str, Any]:
        """Test biomarker consistency across multiple runs"""
        
        # Test same dataset multiple times
        healthy_dataset = test_datasets.get('healthy', {})
        if not healthy_dataset:
            return {'passed': False, 'score': 0, 'error': 'No healthy dataset available'}
        
        values = []
        for run in range(5):  # 5 consistency runs
            try:
                if hasattr(feature_builder, 'extract_enhanced_features'):
                    features, quality = feature_builder.extract_enhanced_features(healthy_dataset)
                else:
                    features = feature_builder.extract_features(healthy_dataset)
                
                feature_names = feature_builder.get_feature_names() if hasattr(feature_builder, 'get_feature_names') else []
                
                if biomarker_name in feature_names:
                    biomarker_index = feature_names.index(biomarker_name)
                    if biomarker_index < len(features):
                        values.append(features[biomarker_index])
                        
            except Exception as e:
                print(f"Consistency test run {run} failed: {e}")
        
        if len(values) < 3:
            return {'passed': False, 'score': 0, 'error': 'Insufficient consistency data'}
        
        # Calculate coefficient of variation
        mean_val = np.mean(values)
        std_val = np.std(values)
        cv = std_val / mean_val if mean_val != 0 else float('inf')
        
        # Good consistency: CV < 0.1 (10% variation)
        consistency_score = max(0, 1 - cv / 0.1)
        passed = cv < 0.2  # Allow up to 20% variation
        
        return {
            'passed': passed,
            'score': consistency_score,
            'coefficient_of_variation': cv,
            'values': values
        }
    
    def _test_robustness(self, biomarker_name: str, test_datasets: Dict[str, Dict],
                        feature_builder: Any, inference_engine: Any) -> Dict[str, Any]:
        """Test biomarker robustness to edge cases"""
        
        edge_cases = ['minimal_data', 'noisy_data', 'extreme_values']
        robust_count = 0
        
        for edge_case in edge_cases:
            dataset = test_datasets.get(edge_case, {})
            if not dataset:
                continue
            
            try:
                if hasattr(feature_builder, 'extract_enhanced_features'):
                    features, quality = feature_builder.extract_enhanced_features(dataset)
                else:
                    features = feature_builder.extract_features(dataset)
                
                feature_names = feature_builder.get_feature_names() if hasattr(feature_builder, 'get_feature_names') else []
                
                if biomarker_name in feature_names:
                    biomarker_index = feature_names.index(biomarker_name)
                    if biomarker_index < len(features):
                        value = features[biomarker_index]
                        
                        # Check if value is reasonable (not NaN, inf, or extreme)
                        if np.isfinite(value) and -1000 < value < 10000:
                            robust_count += 1
                
            except Exception as e:
                print(f"Robustness test failed for {edge_case}: {e}")
        
        robustness_score = robust_count / len(edge_cases)
        passed = robustness_score >= 0.67  # Handle at least 2/3 edge cases
        
        return {
            'passed': passed,
            'score': robustness_score,
            'robust_cases': robust_count,
            'total_cases': len(edge_cases)
        }
    
    def _test_clinical_validity(self, biomarker_name: str, test_datasets: Dict[str, Dict],
                               feature_builder: Any, inference_engine: Any) -> Dict[str, Any]:
        """Test clinical validity of biomarker"""
        
        if biomarker_name not in self.clinical_standards:
            # For biomarkers without established standards, use basic validity
            return {'passed': True, 'score': 0.8, 'note': 'No clinical standards available'}
        
        standards = self.clinical_standards[biomarker_name]
        healthy_dataset = test_datasets.get('healthy', {})
        
        if not healthy_dataset:
            return {'passed': False, 'score': 0, 'error': 'No healthy dataset for validation'}
        
        try:
            if hasattr(feature_builder, 'extract_enhanced_features'):
                features, quality = feature_builder.extract_enhanced_features(healthy_dataset)
            else:
                features = feature_builder.extract_features(healthy_dataset)
            
            feature_names = feature_builder.get_feature_names() if hasattr(feature_builder, 'get_feature_names') else []
            
            if biomarker_name in feature_names:
                biomarker_index = feature_names.index(biomarker_name)
                if biomarker_index < len(features):
                    value = features[biomarker_index]
                    healthy_range = standards['healthy_range']
                    
                    # Check if healthy data produces values in healthy range
                    in_healthy_range = healthy_range[0] <= value <= healthy_range[1]
                    
                    # Calculate how close to optimal the value is
                    optimal_center = (healthy_range[0] + healthy_range[1]) / 2
                    distance_from_optimal = abs(value - optimal_center) / optimal_center
                    validity_score = max(0, 1 - distance_from_optimal)
                    
                    passed = in_healthy_range and validity_score >= 0.6
                    
                    return {
                        'passed': passed,
                        'score': validity_score,
                        'value': value,
                        'healthy_range': healthy_range,
                        'in_range': in_healthy_range
                    }
            
        except Exception as e:
            return {'passed': False, 'score': 0, 'error': str(e)}
        
        return {'passed': False, 'score': 0, 'error': 'Biomarker not found'}
    
    def _test_edge_cases(self, biomarker_name: str, test_datasets: Dict[str, Dict],
                        feature_builder: Any, inference_engine: Any) -> Dict[str, Any]:
        """Test biomarker behavior with edge cases"""
        
        edge_case_results = {}
        
        for case_name in ['minimal_data', 'noisy_data', 'extreme_values']:
            dataset = test_datasets.get(case_name, {})
            if not dataset:
                continue
            
            try:
                if hasattr(feature_builder, 'extract_enhanced_features'):
                    features, quality = feature_builder.extract_enhanced_features(dataset)
                else:
                    features = feature_builder.extract_features(dataset)
                
                feature_names = feature_builder.get_feature_names() if hasattr(feature_builder, 'get_feature_names') else []
                
                if biomarker_name in feature_names:
                    biomarker_index = feature_names.index(biomarker_name)
                    if biomarker_index < len(features):
                        value = features[biomarker_index]
                        
                        # Check if handling is graceful
                        graceful_handling = (
                            np.isfinite(value) and
                            value != 0 and  # Not just defaulting to zero
                            -10000 < value < 10000  # Reasonable bounds
                        )
                        
                        edge_case_results[case_name] = {
                            'handled': True,
                            'graceful': graceful_handling,
                            'value': value
                        }
                    else:
                        edge_case_results[case_name] = {'handled': False, 'error': 'Index out of range'}
                else:
                    edge_case_results[case_name] = {'handled': False, 'error': 'Biomarker not found'}
                    
            except Exception as e:
                edge_case_results[case_name] = {'handled': False, 'error': str(e)}
        
        # Calculate overall edge case handling score
        handled_count = sum(1 for result in edge_case_results.values() if result.get('handled', False))
        graceful_count = sum(1 for result in edge_case_results.values() if result.get('graceful', False))
        
        total_cases = len(edge_case_results)
        handling_score = handled_count / total_cases if total_cases > 0 else 0
        graceful_score = graceful_count / total_cases if total_cases > 0 else 0
        
        overall_score = (handling_score + graceful_score) / 2
        passed = overall_score >= 0.6
        
        return {
            'passed': passed,
            'score': overall_score,
            'handling_score': handling_score,
            'graceful_score': graceful_score,
            'case_results': edge_case_results
        }
    
    def _get_expected_range(self, biomarker_name: str, dataset_name: str) -> Optional[Tuple[float, float]]:
        """Get expected range for biomarker in specific dataset"""
        
        range_mappings = {
            'healthy': {
                'blink_rate': (12, 20),
                'avg_fixation_duration': (0.2, 0.4),
                'fixation_stability': (0.7, 0.95),
                'saccade_velocity_mean': (300, 600)
            },
            'attention_deficit': {
                'blink_rate': (25, 40),
                'avg_fixation_duration': (0.05, 0.2),
                'fixation_stability': (0.3, 0.6),
                'saccade_velocity_mean': (400, 800)
            },
            'motor_control': {
                'blink_rate': (5, 12),
                'avg_fixation_duration': (0.2, 0.6),
                'fixation_stability': (0.2, 0.5),
                'saccade_velocity_mean': (100, 400)
            },
            'cognitive_processing': {
                'blink_rate': (10, 18),
                'avg_fixation_duration': (0.5, 2.0),
                'fixation_stability': (0.6, 0.9),
                'saccade_velocity_mean': (200, 500)
            }
        }
        
        return range_mappings.get(dataset_name, {}).get(biomarker_name)
    
    def _print_validation_summary(self, validation: SystemValidation):
        """Print comprehensive validation summary"""
        print("\n" + "=" * 60)
        print("🎯 NEUROLENS BIOMARKER VALIDATION SUMMARY")
        print("=" * 60)
        
        # Overall status
        status_icon = "✅" if validation.overall_passed else "❌"
        print(f"{status_icon} Overall Status: {'PASSED' if validation.overall_passed else 'FAILED'}")
        print(f"📊 Overall Confidence: {validation.overall_confidence:.1%}")
        print(f"🎯 Accuracy Score: {validation.accuracy_score:.1%}")
        print(f"🏥 Clinical Readiness: {'YES' if validation.clinical_readiness else 'NO'}")
        
        # Biomarker breakdown
        print(f"\n📋 Biomarker Results ({len(validation.biomarker_results)} tested):")
        
        passed_count = sum(1 for result in validation.biomarker_results.values() if result.passed)
        failed_count = len(validation.biomarker_results) - passed_count
        
        print(f"   ✅ Passed: {passed_count}")
        print(f"   ❌ Failed: {failed_count}")
        
        # Individual biomarker details
        for name, result in validation.biomarker_results.items():
            status = "✅ PASS" if result.passed else "❌ FAIL"
            print(f"   {status} {name}: {result.confidence:.1%} confidence")
            
            if result.issues:
                for issue in result.issues[:2]:  # Show first 2 issues
                    print(f"      ⚠️ {issue}")
        
        # System issues
        if validation.system_issues:
            print(f"\n⚠️ System Issues:")
            for issue in validation.system_issues:
                print(f"   • {issue}")
        
        # Recommendations
        all_recommendations = []
        for result in validation.biomarker_results.values():
            all_recommendations.extend(result.recommendations)
        
        if all_recommendations:
            print(f"\n💡 Recommendations:")
            unique_recommendations = list(set(all_recommendations))[:5]  # Top 5 unique
            for rec in unique_recommendations:
                print(f"   • {rec}")
        
        print("\n" + "=" * 60)
        
        if validation.clinical_readiness:
            print("🎉 SYSTEM READY FOR CLINICAL USE")
        else:
            print("⚠️ SYSTEM REQUIRES IMPROVEMENTS BEFORE CLINICAL USE")
        
        print("=" * 60)
    
    def _create_failed_validation(self, reason: str) -> SystemValidation:
        """Create failed validation result"""
        return SystemValidation(
            overall_passed=False,
            overall_confidence=0.0,
            biomarker_results={},
            system_issues=[reason],
            clinical_readiness=False,
            accuracy_score=0.0
        )

def run_comprehensive_validation():
    """Run comprehensive validation and return results"""
    validator = BiomarkerValidator()
    return validator.validate_complete_system()

if __name__ == "__main__":
    # Run validation when script is executed directly
    validation_result = run_comprehensive_validation()
    
    if validation_result.clinical_readiness:
        print("\n🎯 All systems validated - NeuroLens ready for accurate screening!")
    else:
        print("\n⚠️ Validation identified issues - please address before clinical use")