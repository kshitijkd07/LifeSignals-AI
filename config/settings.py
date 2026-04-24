"""
NeuroLens Configuration Settings
Centralized configuration management for the system
"""

import os
from typing import Dict, Any
import json

class NeuroLensConfig:
    """Configuration manager for NeuroLens system"""
    
    def __init__(self):
        self.config_file = "config/neurolens_config.json"
        self.default_config = {
            # Vision System Settings
            "vision": {
                "camera_index": 0,
                "frame_width": 640,
                "frame_height": 480,
                "fps": 30,
                "blink_threshold": 0.25,
                "fixation_threshold": 30,
                "fixation_duration_threshold": 0.1
            },
            
            # Assessment Settings
            "assessment": {
                "duration_seconds": 60,
                "min_data_points": 30,
                "update_interval_frames": 10,
                "countdown_seconds": 3
            },
            
            # Feature Extraction Settings
            "features": {
                "blink_rate_max": 60,
                "stability_normalization": 1000,
                "attention_score_max": 1.0,
                "microsaccade_min_velocity": 10,
                "microsaccade_max_velocity": 100,
                "microsaccade_max_displacement": 20
            },
            
            # Model Settings
            "models": {
                "models_directory": "models",
                "dataset_directory": "dataset",
                "use_fallback_inference": True,
                "confidence_threshold": 0.5
            },
            
            # UI Settings
            "ui": {
                "theme": "light",
                "show_debug_info": False,
                "auto_redirect_delay": 2,
                "progress_update_interval": 0.5
            },
            
            # Risk Assessment Settings
            "risk": {
                "low_threshold": 30,
                "high_threshold": 70,
                "normal_ranges": {
                    "blink_rate": {"min": 10, "max": 20, "optimal": 15},
                    "avg_fixation_duration": {"min": 0.2, "max": 0.4, "optimal": 0.3},
                    "fixation_stability": {"min": 0.6, "max": 1.0, "optimal": 0.8},
                    "saccade_velocity_mean": {"min": 30, "max": 70, "optimal": 50},
                    "saccade_velocity_std": {"min": 10, "max": 30, "optimal": 20},
                    "gaze_drift_variance": {"min": 200, "max": 800, "optimal": 500},
                    "attention_variance": {"min": 2000, "max": 4000, "optimal": 3000},
                    "microsaccade_rate": {"min": 1.5, "max": 2.5, "optimal": 2.0}
                }
            },
            
            # Logging Settings
            "logging": {
                "level": "INFO",
                "log_file": "logs/neurolens.log",
                "max_log_size_mb": 10,
                "backup_count": 5
            }
        }
        
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from file or create default"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                # Merge with defaults to ensure all keys exist
                return self._merge_configs(self.default_config, config)
            else:
                # Create config directory if it doesn't exist
                os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
                self.save_config(self.default_config)
                return self.default_config.copy()
        except Exception as e:
            print(f"Error loading config: {e}, using defaults")
            return self.default_config.copy()
    
    def save_config(self, config: Dict[str, Any] = None):
        """Save configuration to file"""
        try:
            config_to_save = config or self.config
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            with open(self.config_file, 'w') as f:
                json.dump(config_to_save, f, indent=2)
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def _merge_configs(self, default: Dict, user: Dict) -> Dict:
        """Recursively merge user config with defaults"""
        result = default.copy()
        for key, value in user.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value
        return result
    
    def get(self, section: str, key: str = None, default=None):
        """Get configuration value"""
        try:
            if key is None:
                return self.config.get(section, default)
            return self.config.get(section, {}).get(key, default)
        except Exception:
            return default
    
    def set(self, section: str, key: str, value):
        """Set configuration value"""
        if section not in self.config:
            self.config[section] = {}
        self.config[section][key] = value
        self.save_config()
    
    def get_vision_config(self) -> Dict[str, Any]:
        """Get vision system configuration"""
        return self.config.get("vision", {})
    
    def get_assessment_config(self) -> Dict[str, Any]:
        """Get assessment configuration"""
        return self.config.get("assessment", {})
    
    def get_risk_config(self) -> Dict[str, Any]:
        """Get risk assessment configuration"""
        return self.config.get("risk", {})
    
    def get_normal_ranges(self) -> Dict[str, Dict]:
        """Get normal ranges for biomarkers"""
        return self.config.get("risk", {}).get("normal_ranges", {})
    
    def update_from_calibration(self, calibration_data: Dict[str, Any]):
        """Update configuration based on calibration results"""
        try:
            # Update vision settings based on calibration
            if "blink_threshold" in calibration_data:
                self.set("vision", "blink_threshold", calibration_data["blink_threshold"])
            
            if "fixation_threshold" in calibration_data:
                self.set("vision", "fixation_threshold", calibration_data["fixation_threshold"])
            
            # Update normal ranges if provided
            if "normal_ranges" in calibration_data:
                current_ranges = self.get_normal_ranges()
                current_ranges.update(calibration_data["normal_ranges"])
                self.config["risk"]["normal_ranges"] = current_ranges
                self.save_config()
            
            print("Configuration updated from calibration")
            
        except Exception as e:
            print(f"Error updating config from calibration: {e}")

# Global configuration instance
config = NeuroLensConfig()