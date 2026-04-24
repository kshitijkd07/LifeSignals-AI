"""
NeuroLens System Health Monitor
Monitors system performance, resource usage, and component health
"""

import psutil
import cv2
import numpy as np
import time
import threading
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import os
import json

class SystemHealthMonitor:
    """Comprehensive system health monitoring"""
    
    def __init__(self):
        self.monitoring_active = False
        self.health_data = {
            'system': {},
            'camera': {},
            'models': {},
            'performance': {},
            'errors': []
        }
        self.monitoring_thread = None
        self.last_check_time = None
    
    def start_monitoring(self):
        """Start continuous system monitoring"""
        if not self.monitoring_active:
            self.monitoring_active = True
            self.monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
            self.monitoring_thread.start()
    
    def stop_monitoring(self):
        """Stop system monitoring"""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)
    
    def _monitoring_loop(self):
        """Main monitoring loop"""
        while self.monitoring_active:
            try:
                self._update_system_metrics()
                self._check_camera_health()
                self._check_model_availability()
                self._cleanup_old_data()
                
                self.last_check_time = datetime.now()
                time.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                self._log_error("monitoring_loop", e)
                time.sleep(60)  # Wait longer on error
    
    def _update_system_metrics(self):
        """Update system resource metrics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_available_gb = memory.available / (1024**3)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent
            disk_free_gb = disk.free / (1024**3)
            
            # Process info
            process = psutil.Process()
            process_memory_mb = process.memory_info().rss / (1024**2)
            process_cpu_percent = process.cpu_percent()
            
            self.health_data['system'] = {
                'timestamp': datetime.now(),
                'cpu_percent': cpu_percent,
                'memory_percent': memory_percent,
                'memory_available_gb': memory_available_gb,
                'disk_percent': disk_percent,
                'disk_free_gb': disk_free_gb,
                'process_memory_mb': process_memory_mb,
                'process_cpu_percent': process_cpu_percent,
                'status': self._determine_system_status(cpu_percent, memory_percent, disk_percent)
            }
            
        except Exception as e:
            self._log_error("system_metrics", e)
    
    def _check_camera_health(self):
        """Check camera availability and performance"""
        try:
            camera_status = {
                'timestamp': datetime.now(),
                'available': False,
                'resolution': None,
                'fps': None,
                'test_successful': False,
                'error_message': None
            }
            
            # Test camera access
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                camera_status['available'] = True
                
                # Get camera properties
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                camera_status['resolution'] = (width, height)
                camera_status['fps'] = fps
                
                # Test frame capture
                ret, frame = cap.read()
                if ret and frame is not None:
                    camera_status['test_successful'] = True
                    
                    # Analyze frame quality
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    brightness = np.mean(gray)
                    contrast = np.std(gray)
                    
                    camera_status['brightness'] = brightness
                    camera_status['contrast'] = contrast
                    camera_status['frame_quality'] = self._assess_frame_quality(brightness, contrast)
                
                cap.release()
            else:
                camera_status['error_message'] = "Cannot open camera"
            
            self.health_data['camera'] = camera_status
            
        except Exception as e:
            self.health_data['camera'] = {
                'timestamp': datetime.now(),
                'available': False,
                'error_message': str(e)
            }
            self._log_error("camera_health", e)
    
    def _check_model_availability(self):
        """Check ML model availability and status"""
        try:
            model_status = {
                'timestamp': datetime.now(),
                'binary_model': False,
                'multiclass_model': False,
                'scaler': False,
                'feature_names': False,
                'inference_ready': False
            }
            
            models_dir = 'models'
            if os.path.exists(models_dir):
                # Check for model files
                model_files = {
                    'binary_model': 'binary_model.pkl',
                    'multiclass_model': 'multiclass_model.pkl',
                    'scaler': 'scaler.pkl',
                    'feature_names': 'feature_names.pkl'
                }
                
                for model_name, filename in model_files.items():
                    filepath = os.path.join(models_dir, filename)
                    model_status[model_name] = os.path.exists(filepath)
                
                # Test inference engine
                try:
                    from engine.inference import InferenceEngine
                    engine = InferenceEngine()
                    model_status['inference_ready'] = engine.is_ready()
                except Exception as e:
                    model_status['inference_error'] = str(e)
            
            self.health_data['models'] = model_status
            
        except Exception as e:
            self._log_error("model_availability", e)
    
    def _assess_frame_quality(self, brightness: float, contrast: float) -> str:
        """Assess frame quality based on brightness and contrast"""
        if 80 <= brightness <= 180 and 30 <= contrast <= 80:
            return "excellent"
        elif 60 <= brightness <= 200 and 20 <= contrast <= 100:
            return "good"
        elif 40 <= brightness <= 220 and 15 <= contrast <= 120:
            return "fair"
        else:
            return "poor"
    
    def _determine_system_status(self, cpu: float, memory: float, disk: float) -> str:
        """Determine overall system status"""
        if cpu > 90 or memory > 90 or disk > 95:
            return "critical"
        elif cpu > 70 or memory > 80 or disk > 85:
            return "warning"
        else:
            return "healthy"
    
    def _cleanup_old_data(self):
        """Clean up old monitoring data"""
        try:
            # Remove error entries older than 24 hours
            cutoff_time = datetime.now() - timedelta(hours=24)
            self.health_data['errors'] = [
                error for error in self.health_data['errors']
                if error.get('timestamp', datetime.min) > cutoff_time
            ]
        except Exception as e:
            self._log_error("cleanup", e)
    
    def _log_error(self, component: str, error: Exception):
        """Log error to health data"""
        error_entry = {
            'timestamp': datetime.now(),
            'component': component,
            'error_type': type(error).__name__,
            'error_message': str(error)
        }
        self.health_data['errors'].append(error_entry)
        
        # Keep only last 100 errors
        if len(self.health_data['errors']) > 100:
            self.health_data['errors'] = self.health_data['errors'][-100:]
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get current health status"""
        return {
            'overall_status': self._get_overall_status(),
            'last_check': self.last_check_time,
            'system': self.health_data.get('system', {}),
            'camera': self.health_data.get('camera', {}),
            'models': self.health_data.get('models', {}),
            'recent_errors': self.health_data['errors'][-5:],  # Last 5 errors
            'monitoring_active': self.monitoring_active
        }
    
    def _get_overall_status(self) -> str:
        """Determine overall system health status"""
        system_status = self.health_data.get('system', {}).get('status', 'unknown')
        camera_available = self.health_data.get('camera', {}).get('available', False)
        models_ready = self.health_data.get('models', {}).get('inference_ready', False)
        
        if system_status == 'critical':
            return 'critical'
        elif not camera_available:
            return 'warning'
        elif system_status == 'warning':
            return 'warning'
        elif not models_ready:
            return 'degraded'
        else:
            return 'healthy'
    
    def get_performance_recommendations(self) -> List[str]:
        """Get performance improvement recommendations"""
        recommendations = []
        
        system_data = self.health_data.get('system', {})
        camera_data = self.health_data.get('camera', {})
        
        # System recommendations
        if system_data.get('cpu_percent', 0) > 80:
            recommendations.append("High CPU usage detected. Close unnecessary applications.")
        
        if system_data.get('memory_percent', 0) > 85:
            recommendations.append("High memory usage detected. Consider restarting the application.")
        
        if system_data.get('disk_percent', 0) > 90:
            recommendations.append("Low disk space. Free up disk space for optimal performance.")
        
        # Camera recommendations
        if not camera_data.get('available', False):
            recommendations.append("Camera not available. Check camera permissions and connections.")
        elif camera_data.get('frame_quality') == 'poor':
            recommendations.append("Poor camera quality detected. Improve lighting conditions.")
        
        # Model recommendations
        models_data = self.health_data.get('models', {})
        if not models_data.get('inference_ready', False):
            recommendations.append("ML models not ready. Run 'python setup.py' to initialize models.")
        
        return recommendations
    
    def export_health_report(self, filepath: str = None) -> str:
        """Export comprehensive health report"""
        if filepath is None:
            filepath = f"logs/health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        try:
            report = {
                'report_timestamp': datetime.now().isoformat(),
                'health_status': self.get_health_status(),
                'recommendations': self.get_performance_recommendations(),
                'full_health_data': self.health_data
            }
            
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w') as f:
                json.dump(report, f, default=str, indent=2)
            
            return filepath
            
        except Exception as e:
            self._log_error("export_report", e)
            return None
    
    def run_diagnostic(self) -> Dict[str, Any]:
        """Run comprehensive system diagnostic"""
        diagnostic_results = {
            'timestamp': datetime.now(),
            'tests': {}
        }
        
        # Test 1: System resources
        try:
            self._update_system_metrics()
            diagnostic_results['tests']['system_resources'] = {
                'status': 'pass' if self.health_data['system']['status'] != 'critical' else 'fail',
                'details': self.health_data['system']
            }
        except Exception as e:
            diagnostic_results['tests']['system_resources'] = {
                'status': 'error',
                'error': str(e)
            }
        
        # Test 2: Camera functionality
        try:
            self._check_camera_health()
            camera_ok = self.health_data['camera'].get('test_successful', False)
            diagnostic_results['tests']['camera'] = {
                'status': 'pass' if camera_ok else 'fail',
                'details': self.health_data['camera']
            }
        except Exception as e:
            diagnostic_results['tests']['camera'] = {
                'status': 'error',
                'error': str(e)
            }
        
        # Test 3: Model availability
        try:
            self._check_model_availability()
            models_ok = self.health_data['models'].get('inference_ready', False)
            diagnostic_results['tests']['models'] = {
                'status': 'pass' if models_ok else 'warning',
                'details': self.health_data['models']
            }
        except Exception as e:
            diagnostic_results['tests']['models'] = {
                'status': 'error',
                'error': str(e)
            }
        
        # Test 4: File system permissions
        try:
            test_dirs = ['logs', 'models', 'dataset']
            permissions_ok = True
            permission_details = {}
            
            for directory in test_dirs:
                try:
                    os.makedirs(directory, exist_ok=True)
                    test_file = os.path.join(directory, 'test_write.tmp')
                    with open(test_file, 'w') as f:
                        f.write('test')
                    os.remove(test_file)
                    permission_details[directory] = 'writable'
                except Exception as e:
                    permissions_ok = False
                    permission_details[directory] = f'error: {str(e)}'
            
            diagnostic_results['tests']['file_permissions'] = {
                'status': 'pass' if permissions_ok else 'fail',
                'details': permission_details
            }
        except Exception as e:
            diagnostic_results['tests']['file_permissions'] = {
                'status': 'error',
                'error': str(e)
            }
        
        # Overall diagnostic status
        test_statuses = [test['status'] for test in diagnostic_results['tests'].values()]
        if 'error' in test_statuses or 'fail' in test_statuses:
            diagnostic_results['overall_status'] = 'issues_detected'
        elif 'warning' in test_statuses:
            diagnostic_results['overall_status'] = 'warnings'
        else:
            diagnostic_results['overall_status'] = 'healthy'
        
        return diagnostic_results

# Global monitor instance
system_monitor = SystemHealthMonitor()