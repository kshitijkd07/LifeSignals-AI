"""
NeuroLens Logging System
Comprehensive logging and monitoring for the system
"""

import logging
import os
import sys
from datetime import datetime
from typing import Dict, Any, Optional
import json
from logging.handlers import RotatingFileHandler

class NeuroLensLogger:
    """Enhanced logging system for NeuroLens"""
    
    def __init__(self, name: str = "NeuroLens", log_level: str = "INFO"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Prevent duplicate handlers
        if not self.logger.handlers:
            self._setup_handlers()
        
        self.session_data = {}
        self.performance_metrics = {}
    
    def _setup_handlers(self):
        """Setup logging handlers"""
        # Create logs directory
        os.makedirs("logs", exist_ok=True)
        
        # File handler with rotation
        file_handler = RotatingFileHandler(
            "logs/neurolens.log",
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def info(self, message: str, extra_data: Dict = None):
        """Log info message"""
        self.logger.info(message)
        if extra_data:
            self.logger.debug(f"Extra data: {json.dumps(extra_data, default=str)}")
    
    def warning(self, message: str, extra_data: Dict = None):
        """Log warning message"""
        self.logger.warning(message)
        if extra_data:
            self.logger.debug(f"Extra data: {json.dumps(extra_data, default=str)}")
    
    def error(self, message: str, exception: Exception = None, extra_data: Dict = None):
        """Log error message"""
        self.logger.error(message)
        if exception:
            self.logger.exception(f"Exception details: {str(exception)}")
        if extra_data:
            self.logger.debug(f"Extra data: {json.dumps(extra_data, default=str)}")
    
    def debug(self, message: str, extra_data: Dict = None):
        """Log debug message"""
        self.logger.debug(message)
        if extra_data:
            self.logger.debug(f"Extra data: {json.dumps(extra_data, default=str)}")
    
    def log_session_start(self, session_id: str, user_data: Dict = None):
        """Log session start"""
        self.session_data[session_id] = {
            'start_time': datetime.now(),
            'user_data': user_data or {},
            'events': []
        }
        self.info(f"Session started: {session_id}", user_data)
    
    def log_session_event(self, session_id: str, event_type: str, event_data: Dict = None):
        """Log session event"""
        if session_id in self.session_data:
            event = {
                'timestamp': datetime.now(),
                'type': event_type,
                'data': event_data or {}
            }
            self.session_data[session_id]['events'].append(event)
            self.debug(f"Session event - {session_id}: {event_type}", event_data)
    
    def log_session_end(self, session_id: str, results: Dict = None):
        """Log session end"""
        if session_id in self.session_data:
            self.session_data[session_id]['end_time'] = datetime.now()
            self.session_data[session_id]['results'] = results or {}
            
            # Calculate session duration
            start_time = self.session_data[session_id]['start_time']
            end_time = self.session_data[session_id]['end_time']
            duration = (end_time - start_time).total_seconds()
            
            self.info(f"Session completed: {session_id} (Duration: {duration:.1f}s)", results)
            
            # Save session data to file
            self._save_session_data(session_id)
    
    def _save_session_data(self, session_id: str):
        """Save session data to file"""
        try:
            session_file = f"logs/session_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(session_file, 'w') as f:
                json.dump(self.session_data[session_id], f, default=str, indent=2)
            self.debug(f"Session data saved: {session_file}")
        except Exception as e:
            self.error(f"Failed to save session data: {session_id}", e)
    
    def log_performance_metric(self, metric_name: str, value: float, context: Dict = None):
        """Log performance metric"""
        if metric_name not in self.performance_metrics:
            self.performance_metrics[metric_name] = []
        
        metric_entry = {
            'timestamp': datetime.now(),
            'value': value,
            'context': context or {}
        }
        self.performance_metrics[metric_name].append(metric_entry)
        
        self.debug(f"Performance metric - {metric_name}: {value}", context)
    
    def log_assessment_start(self, assessment_id: str, config: Dict = None):
        """Log assessment start"""
        self.log_session_event(assessment_id, "assessment_start", {
            'config': config,
            'timestamp': datetime.now().isoformat()
        })
    
    def log_assessment_frame(self, assessment_id: str, frame_data: Dict):
        """Log assessment frame data (sampling for performance)"""
        # Only log every 30th frame to avoid overwhelming logs
        frame_count = frame_data.get('frame_count', 0)
        if frame_count % 30 == 0:
            self.log_session_event(assessment_id, "assessment_frame", {
                'frame_count': frame_count,
                'face_detected': frame_data.get('face_detected', False),
                'blink_detected': frame_data.get('blink_detected', False),
                'gaze_point': frame_data.get('gaze_point'),
                'processing_time_ms': frame_data.get('processing_time_ms', 0)
            })
    
    def log_assessment_complete(self, assessment_id: str, results: Dict):
        """Log assessment completion"""
        self.log_session_event(assessment_id, "assessment_complete", {
            'results': results,
            'timestamp': datetime.now().isoformat()
        })
    
    def log_feature_extraction(self, assessment_id: str, features: Dict):
        """Log feature extraction results"""
        self.log_session_event(assessment_id, "feature_extraction", {
            'features': features,
            'timestamp': datetime.now().isoformat()
        })
    
    def log_inference_results(self, assessment_id: str, inference_data: Dict):
        """Log ML inference results"""
        self.log_session_event(assessment_id, "inference_results", {
            'risk_score': inference_data.get('risk_score'),
            'risk_level': inference_data.get('risk_level'),
            'condition_probabilities': inference_data.get('condition_probabilities'),
            'model_used': inference_data.get('model_used', 'fallback'),
            'timestamp': datetime.now().isoformat()
        })
    
    def log_system_error(self, component: str, error: Exception, context: Dict = None):
        """Log system error with context"""
        error_data = {
            'component': component,
            'error_type': type(error).__name__,
            'error_message': str(error),
            'context': context or {},
            'timestamp': datetime.now().isoformat()
        }
        self.error(f"System error in {component}: {str(error)}", error, error_data)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance metrics summary"""
        summary = {}
        for metric_name, entries in self.performance_metrics.items():
            if entries:
                values = [entry['value'] for entry in entries]
                summary[metric_name] = {
                    'count': len(values),
                    'mean': sum(values) / len(values),
                    'min': min(values),
                    'max': max(values),
                    'latest': values[-1]
                }
        return summary
    
    def export_session_data(self, session_id: str, format: str = 'json') -> Optional[str]:
        """Export session data in specified format"""
        if session_id not in self.session_data:
            return None
        
        try:
            if format.lower() == 'json':
                filename = f"logs/export_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                with open(filename, 'w') as f:
                    json.dump(self.session_data[session_id], f, default=str, indent=2)
                return filename
            else:
                self.warning(f"Unsupported export format: {format}")
                return None
        except Exception as e:
            self.error(f"Failed to export session data: {session_id}", e)
            return None

# Global logger instance
logger = NeuroLensLogger()

# Convenience functions
def log_info(message: str, extra_data: Dict = None):
    logger.info(message, extra_data)

def log_warning(message: str, extra_data: Dict = None):
    logger.warning(message, extra_data)

def log_error(message: str, exception: Exception = None, extra_data: Dict = None):
    logger.error(message, exception, extra_data)

def log_debug(message: str, extra_data: Dict = None):
    logger.debug(message, extra_data)