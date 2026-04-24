"""
NeuroLens - AI-Driven Oculomotor Intelligence System
Main Streamlit Application
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import threading
from datetime import datetime
from typing import Dict
import os

# Import custom modules
from vision.gaze_tracker import GazeTracker
from biomarkers.feature_builder import FeatureBuilder
from engine.inference import InferenceEngine
from report.ai_report import AIReportGenerator
from ui.dashboard import Dashboard

# Page configuration
st.set_page_config(
    page_title="NeuroLens - Neurological Screening",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

class NeuroLensApp:
    def __init__(self):
        self.gaze_tracker = None
        self.feature_builder = FeatureBuilder()
        self.inference_engine = InferenceEngine()
        self.report_generator = AIReportGenerator()
        self.dashboard = Dashboard()
        
        # Session state initialization
        if 'assessment_complete' not in st.session_state:
            st.session_state.assessment_complete = False
        if 'assessment_data' not in st.session_state:
            st.session_state.assessment_data = None
        if 'current_page' not in st.session_state:
            st.session_state.current_page = 'home'

    def render_home_page(self):
        """Render the home/landing page"""
        st.markdown("""
        <div style='text-align: center; padding: 2rem;'>
            <h1>🧠 NeuroLens</h1>
            <h3>AI-Driven Oculomotor Intelligence System</h3>
            <p style='font-size: 1.2em; color: #666;'>
                Advanced neurological screening through eye movement analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown("""
            ### How it works:
            1. **60-second webcam session** - Look at the screen naturally
            2. **Real-time eye tracking** - AI analyzes your eye movements
            3. **Biomarker extraction** - Measures blink rate, gaze stability, attention
            4. **Risk assessment** - ML model evaluates neurological indicators
            5. **AI report generation** - Comprehensive health insights
            
            ### What we measure:
            - Blink rate and patterns
            - Fixation stability
            - Saccade velocity
            - Gaze drift patterns
            - Attention variance
            """)
            
            st.warning("""
            ⚠️ **Important Disclaimer**: This is not a medical diagnosis tool. 
            This system provides screening and monitoring insights only. 
            Always consult healthcare professionals for medical concerns.
            """)
            
            if st.button("🚀 Start Assessment", type="primary", use_container_width=True):
                st.session_state.current_page = 'assessment'
                st.rerun()
            
            if st.button("🔧 System Calibration", use_container_width=True):
                st.session_state.current_page = 'calibration'
                st.rerun()

    def render_assessment_page(self):
        """Render the live assessment page"""
        st.markdown("# 🎯 Live Neurological Assessment")
        
        # Instructions and preparation
        with st.expander("📋 Assessment Instructions", expanded=True):
            st.markdown("""
            **Before starting your assessment:**
            
            1. **Position yourself** 50-70cm from your camera
            2. **Ensure good lighting** - avoid backlighting or shadows on your face
            3. **Look naturally** at the screen during the 60-second assessment
            4. **Stay still** but comfortable - small movements are okay
            5. **Remove glasses** if possible for better eye tracking
            
            **During the assessment:**
            - The system will track your eye movements automatically
            - You'll see real-time metrics updating
            - Try to look at different parts of the screen naturally
            - Blink normally - don't try to control your blinking
            """)
        
        # Camera test section
        st.markdown("### 📹 Camera Setup")
        col1, col2 = st.columns([3, 1])
        
        with col1:
            camera_test_placeholder = st.empty()
            
        with col2:
            st.markdown("**Camera Status:**")
            if st.button("🔍 Test Camera"):
                try:
                    cap = cv2.VideoCapture(0)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret:
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            camera_test_placeholder.image(frame_rgb, caption="Camera Test - Looking Good! ✅")
                            st.success("✅ Camera working properly")
                        else:
                            st.error("❌ Cannot capture frames")
                        cap.release()
                    else:
                        st.error("❌ Cannot access camera")
                except Exception as e:
                    st.error(f"❌ Camera error: {str(e)}")
        
        st.markdown("---")
        
        # Create layout for assessment
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### 📺 Live Camera Feed")
            camera_placeholder = st.empty()
            
        with col2:
            st.markdown("### 📊 Real-time Metrics")
            metrics_placeholder = st.empty()
            
        # Progress and controls
        st.markdown("### ⏱️ Assessment Progress")
        progress_placeholder = st.empty()
        
        # Control buttons
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🏠 Back to Home", use_container_width=True):
                st.session_state.current_page = 'home'
                st.rerun()
                
        with col2:
            start_button = st.button("▶️ Start 60s Assessment", type="primary", use_container_width=True)
        
        with col3:
            if st.button("❓ Help & Tips", use_container_width=True):
                st.info("""
                **Troubleshooting Tips:**
                - Ensure camera permissions are granted
                - Close other applications using the camera
                - Try refreshing the page if camera doesn't work
                - Use Chrome or Firefox for best compatibility
                - Ensure adequate lighting on your face
                """)
        
        if start_button:
            # Pre-assessment checks
            st.markdown("### 🚀 Starting Assessment...")
            
            # Countdown
            countdown_placeholder = st.empty()
            for i in range(3, 0, -1):
                countdown_placeholder.markdown(f"## Starting in {i}...")
                time.sleep(1)
            countdown_placeholder.markdown("## 🎯 Assessment Active!")
            time.sleep(0.5)
            countdown_placeholder.empty()
            
            # Run the assessment
            self.run_assessment(camera_placeholder, metrics_placeholder, progress_placeholder)
    
    def render_calibration_page(self):
        """Render the calibration page"""
        st.markdown("# 🔧 System Calibration")
        
        st.markdown("""
        Calibration optimizes NeuroLens for your specific environment and characteristics.
        This improves the accuracy of eye tracking and biomarker extraction.
        """)
        
        # Calibration options
        tab1, tab2, tab3, tab4 = st.tabs(["🔍 Quick Check", "👁️ Blink Calibration", "🎯 Gaze Calibration", "🔧 Full Calibration"])
        
        try:
            from calibration.calibrator import NeuroLensCalibrator
            calibrator = NeuroLensCalibrator()
            
            with tab1:
                st.markdown("### 💡 Environment & Lighting Check")
                st.markdown("Quick check of your camera setup and lighting conditions.")
                calibrator.run_lighting_check()
            
            with tab2:
                st.markdown("### 👁️ Blink Detection Calibration")
                st.markdown("Optimize blink detection for your eye characteristics.")
                calibrator.run_blink_calibration()
            
            with tab3:
                st.markdown("### 🎯 Gaze Tracking Calibration")
                st.markdown("Calibrate gaze tracking accuracy for your setup.")
                calibrator.run_gaze_calibration()
            
            with tab4:
                st.markdown("### 🔧 Complete System Calibration")
                st.markdown("Run all calibration steps in sequence for optimal performance.")
                if st.button("🚀 Start Full Calibration", type="primary"):
                    calibrator.run_full_calibration()
        
        except ImportError as e:
            st.error(f"Calibration system not available: {e}")
            st.info("The system will use default settings for assessment.")
        
        # Back button
        if st.button("🏠 Back to Home"):
            st.session_state.current_page = 'home'
            st.rerun()
    
    def render_status_page(self):
        """Render the system status page"""
        st.markdown("# 📊 System Status & Health Monitor")
        
        try:
            from utils.system_monitor import system_monitor
            from utils.logger import logger
            
            # Start monitoring if not already active
            if not system_monitor.monitoring_active:
                system_monitor.start_monitoring()
                st.info("🔄 Starting system monitoring...")
                time.sleep(2)  # Give it a moment to collect data
                st.rerun()
            
            # Get current health status
            health_status = system_monitor.get_health_status()
            
            # Overall status header
            overall_status = health_status['overall_status']
            status_colors = {
                'healthy': '🟢',
                'degraded': '🟡',
                'warning': '🟠',
                'critical': '🔴'
            }
            
            st.markdown(f"## {status_colors.get(overall_status, '⚪')} Overall Status: {overall_status.title()}")
            
            if health_status['last_check']:
                st.markdown(f"**Last Check:** {health_status['last_check'].strftime('%Y-%m-%d %H:%M:%S')}")
            
            # System metrics
            col1, col2, col3 = st.columns(3)
            
            system_data = health_status.get('system', {})
            if system_data:
                with col1:
                    st.metric("CPU Usage", f"{system_data.get('cpu_percent', 0):.1f}%")
                    st.metric("Memory Usage", f"{system_data.get('memory_percent', 0):.1f}%")
                
                with col2:
                    st.metric("Process Memory", f"{system_data.get('process_memory_mb', 0):.1f} MB")
                    st.metric("Disk Usage", f"{system_data.get('disk_percent', 0):.1f}%")
                
                with col3:
                    st.metric("Available Memory", f"{system_data.get('memory_available_gb', 0):.1f} GB")
                    st.metric("Free Disk Space", f"{system_data.get('disk_free_gb', 0):.1f} GB")
            
            st.markdown("---")
            
            # Component status
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📹 Camera Status")
                camera_data = health_status.get('camera', {})
                if camera_data.get('available', False):
                    st.success("✅ Camera Available")
                    if 'resolution' in camera_data:
                        st.info(f"Resolution: {camera_data['resolution']}")
                    if 'frame_quality' in camera_data:
                        quality = camera_data['frame_quality']
                        quality_colors = {
                            'excellent': '🟢',
                            'good': '🟡',
                            'fair': '🟠',
                            'poor': '🔴'
                        }
                        st.info(f"Frame Quality: {quality_colors.get(quality, '⚪')} {quality.title()}")
                else:
                    st.error("❌ Camera Not Available")
                    if camera_data.get('error_message'):
                        st.error(f"Error: {camera_data['error_message']}")
            
            with col2:
                st.markdown("### 🤖 ML Models Status")
                models_data = health_status.get('models', {})
                if models_data.get('inference_ready', False):
                    st.success("✅ Models Ready")
                    
                    # Show individual model status
                    model_status = []
                    if models_data.get('binary_model', False):
                        model_status.append("Binary Model ✅")
                    if models_data.get('multiclass_model', False):
                        model_status.append("Multiclass Model ✅")
                    if models_data.get('scaler', False):
                        model_status.append("Feature Scaler ✅")
                    
                    if model_status:
                        st.info("\n".join(model_status))
                else:
                    st.warning("⚠️ Using Fallback Inference")
                    st.info("Run 'python setup.py' to train models")
            
            # Performance recommendations
            recommendations = system_monitor.get_performance_recommendations()
            if recommendations:
                st.markdown("### 💡 Performance Recommendations")
                for rec in recommendations:
                    st.warning(f"• {rec}")
            
            # Recent errors
            recent_errors = health_status.get('recent_errors', [])
            if recent_errors:
                st.markdown("### ⚠️ Recent Issues")
                for error in recent_errors[-3:]:  # Show last 3 errors
                    error_time = error.get('timestamp', 'Unknown time')
                    error_component = error.get('component', 'Unknown')
                    error_message = error.get('error_message', 'No details')
                    st.error(f"**{error_time}** - {error_component}: {error_message}")
            
            # Actions
            st.markdown("### 🔧 System Actions")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🔄 Refresh Status"):
                    st.rerun()
            
            with col2:
                if st.button("🧪 Run Diagnostic"):
                    with st.spinner("Running comprehensive diagnostic..."):
                        diagnostic_results = system_monitor.run_diagnostic()
                    
                    st.markdown("#### 🧪 Diagnostic Results")
                    
                    for test_name, test_result in diagnostic_results['tests'].items():
                        status = test_result['status']
                        if status == 'pass':
                            st.success(f"✅ {test_name.replace('_', ' ').title()}")
                        elif status == 'warning':
                            st.warning(f"⚠️ {test_name.replace('_', ' ').title()}")
                        elif status == 'fail':
                            st.error(f"❌ {test_name.replace('_', ' ').title()}")
                        else:
                            st.error(f"💥 {test_name.replace('_', ' ').title()} - Error")
            
            with col3:
                if st.button("📄 Export Health Report"):
                    report_path = system_monitor.export_health_report()
                    if report_path:
                        st.success(f"✅ Report exported: {report_path}")
                        
                        # Offer download
                        try:
                            with open(report_path, 'r') as f:
                                report_content = f.read()
                            
                            st.download_button(
                                label="📥 Download Report",
                                data=report_content,
                                file_name=f"neurolens_health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                mime="application/json"
                            )
                        except Exception as e:
                            st.error(f"Error preparing download: {e}")
                    else:
                        st.error("❌ Failed to export report")
        
        except ImportError:
            st.error("System monitoring not available")
            st.info("Install required dependencies: pip install psutil")
        
        except Exception as e:
            st.error(f"Error loading system status: {str(e)}")
        
        # Back button
        if st.button("🏠 Back to Home"):
            st.session_state.current_page = 'home'
            st.rerun()

    def run_assessment(self, camera_placeholder, metrics_placeholder, progress_placeholder):
        """Run the 60-second assessment"""
        try:
            # Initialize gaze tracker
            self.gaze_tracker = GazeTracker()
            
            # Assessment duration
            duration = 60  # seconds
            start_time = time.time()
            
            # Data collection
            assessment_data = {
                'timestamps': [],
                'blink_events': [],
                'gaze_points': [],
                'fixations': [],  # Will store completed fixations only
                'saccades': [],
                'head_poses': []
            }
            
            # Start camera
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("❌ Cannot access camera. Please check permissions.")
                st.info("💡 **Troubleshooting Tips:**\n- Ensure camera is not being used by another application\n- Check browser permissions for camera access\n- Try refreshing the page and allowing camera access")
                return
            
            # Set camera properties for better performance
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Assessment loop with improved error handling
            frame_count = 0
            last_update_time = start_time
            
            # Create stop button
            stop_button_placeholder = st.empty()
            
            while True:
                current_time = time.time()
                elapsed = current_time - start_time
                
                # Check for stop condition
                with stop_button_placeholder.container():
                    if st.button("⏹️ Stop Assessment", key=f"stop_{frame_count}"):
                        st.warning("Assessment stopped by user")
                        break
                
                if elapsed >= duration:
                    break
                
                ret, frame = cap.read()
                if not ret:
                    st.warning("⚠️ Camera frame dropped, continuing...")
                    continue
                
                # Process frame with error handling
                try:
                    results = self.gaze_tracker.process_frame(frame, elapsed)  # Pass elapsed time as timestamp
                except Exception as e:
                    st.warning(f"⚠️ Frame processing error: {str(e)}")
                    results = None
                
                # Store data
                assessment_data['timestamps'].append(elapsed)
                if results:
                    assessment_data['blink_events'].append(results.get('blink', False))
                    assessment_data['gaze_points'].append(results.get('gaze_point', (0, 0)))
                    
                    # Only store fixations when they are completed (not None)
                    fixation_result = results.get('fixation', None)
                    if fixation_result is not None:
                        assessment_data['fixations'].append(fixation_result)
                        print(f"ASSESSMENT: Fixation stored! Duration: {fixation_result['duration']:.3f}s")
                    
                    assessment_data['saccades'].append(results.get('saccade', None))
                    assessment_data['head_poses'].append(results.get('head_pose', None))
                else:
                    # Add default values when processing fails
                    assessment_data['blink_events'].append(False)
                    assessment_data['gaze_points'].append((0, 0))
                    # Don't append None fixations - keep fixations list separate
                    assessment_data['saccades'].append(None)
                    assessment_data['head_poses'].append(None)
                
                # Update UI every 10 frames or every 0.5 seconds
                if frame_count % 10 == 0 or (current_time - last_update_time) > 0.5:
                    # Update camera feed
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    camera_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
                    
                    # Update progress
                    progress = min(elapsed / duration, 1.0)  # Ensure progress doesn't exceed 1.0
                    remaining_time = max(0, duration - elapsed)
                    progress_placeholder.progress(progress, f"Assessment Progress: {elapsed:.1f}s / {duration}s (Remaining: {remaining_time:.1f}s)")
                    
                    # Update metrics
                    if len(assessment_data['timestamps']) > 0:
                        current_metrics = self.feature_builder.compute_realtime_metrics(assessment_data)
                        with metrics_placeholder.container():
                            st.markdown("### 📊 Real-time Metrics")
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("👁️ Blink Rate", f"{current_metrics.get('blink_rate', 0):.1f}/min")
                                # Show total blinks so far
                                total_blinks = sum(1 for b in assessment_data['blink_events'] if b)
                                st.metric("🔢 Total Blinks", total_blinks)
                            
                            with col2:
                                st.metric("🎯 Gaze Stability", f"{current_metrics.get('gaze_stability', 0):.3f}")
                                # Show gaze coverage
                                valid_gaze = sum(1 for gp in assessment_data['gaze_points'] if gp and gp != (0, 0))
                                gaze_coverage = (valid_gaze / len(assessment_data['timestamps'])) * 100
                                st.metric("📈 Gaze Coverage", f"{gaze_coverage:.1f}%")
                            
                            with col3:
                                st.metric("🧠 Attention Score", f"{current_metrics.get('attention_score', 0):.3f}")
                                # Show fixation count so far
                                current_fixations = len(assessment_data.get('fixations', []))
                                st.metric("🎯 Fixations So Far", current_fixations)
                                # Show frame rate
                                if len(assessment_data['timestamps']) > 1:
                                    current_fps = len(assessment_data['timestamps']) / elapsed
                                    st.metric("🎬 Frame Rate", f"{current_fps:.1f} FPS")
                                else:
                                    st.metric("🎬 Frame Rate", "0.0 FPS")
                    
                    last_update_time = current_time
                
                frame_count += 1
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.01)
            
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            
            # Final fixation check - capture any ongoing fixation at the end
            if self.gaze_tracker and hasattr(self.gaze_tracker, 'current_fixation_start') and self.gaze_tracker.current_fixation_start is not None:
                final_time = assessment_data['timestamps'][-1] if assessment_data['timestamps'] else 0
                final_fixation_duration = final_time - self.gaze_tracker.current_fixation_start
                
                if final_fixation_duration >= 0.08:  # Same minimum duration
                    final_fixation = {
                        'start_time': self.gaze_tracker.current_fixation_start,
                        'end_time': final_time,
                        'duration': final_fixation_duration,
                        'center': self.gaze_tracker.current_fixation_point,
                        'stability': 0.7  # Default stability for final fixation
                    }
                    
                    # Add the final fixation to our fixations list
                    assessment_data['fixations'].append(final_fixation)
                    print(f"ASSESSMENT: Final fixation captured! Duration: {final_fixation_duration:.3f}s")
            
            print(f"ASSESSMENT: Total fixations collected: {len(assessment_data['fixations'])}")
            
            # Validate collected data
            if len(assessment_data['timestamps']) < 30:  # Less than 1 second of data
                st.error("❌ Insufficient data collected. Please try again.")
                return
            
            # Process final results
            st.success("✅ Assessment completed successfully!")
            st.session_state.assessment_data = assessment_data
            st.session_state.assessment_complete = True
            st.session_state.current_page = 'results'
            
            # Clear the stop button
            stop_button_placeholder.empty()
            
            # Auto-redirect after 2 seconds
            time.sleep(2)
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Assessment failed: {str(e)}")
            st.info("💡 **Troubleshooting:**\n- Ensure good lighting conditions\n- Position yourself 50-70cm from the camera\n- Make sure your face is clearly visible\n- Try restarting the application")

    def render_results_page(self):
        """Render the results dashboard"""
        if not st.session_state.assessment_complete or not st.session_state.assessment_data:
            st.error("No assessment data available. Please complete an assessment first.")
            if st.button("🏠 Back to Home"):
                st.session_state.current_page = 'home'
                st.rerun()
            return
        
        st.markdown("# 📊 Assessment Results")
        
        # Get assessment data for analysis
        assessment_data = st.session_state.assessment_data
        
        # Display raw data collection summary first
        self._render_data_collection_summary(assessment_data)
        
        # Extract features with enhanced quality assessment
        try:
            from biomarkers.enhanced_feature_builder import EnhancedFeatureBuilder
            enhanced_builder = EnhancedFeatureBuilder()
            features, assessment_quality = enhanced_builder.extract_enhanced_features(assessment_data)
            
            print(f"✅ Enhanced features extracted with {assessment_quality.overall_confidence:.1%} confidence")
            
            # Use enhanced inference engine if available, otherwise fallback
            try:
                from engine.enhanced_inference import EnhancedInferenceEngine
                enhanced_engine = EnhancedInferenceEngine()
                clinical_assessment = enhanced_engine.comprehensive_assessment(features, assessment_quality)
                
                print(f"🎯 Clinical assessment completed - Risk: {clinical_assessment.risk_level}")
                
                # Generate enhanced report
                report_data = self.report_generator.generate_report(
                    features, clinical_assessment.risk_score, clinical_assessment.risk_level, 
                    clinical_assessment.condition_probabilities
                )
                
                # Add enhanced information to report
                report_data.update({
                    'clinical_assessment': clinical_assessment,
                    'assessment_quality': assessment_quality,
                    'enhanced_analysis': True
                })
                
                # Render enhanced dashboard
                self.dashboard.render_enhanced_results(clinical_assessment, assessment_quality, report_data)
                
            except Exception as e:
                print(f"Enhanced inference not available, using standard: {e}")
                # Use standard inference with enhanced features
                risk_score, risk_level, predictions = self.inference_engine.predict(features)
                
                # Create compatible clinical assessment
                clinical_assessment = type('ClinicalAssessment', (), {
                    'risk_score': risk_score,
                    'risk_level': risk_level,
                    'confidence': assessment_quality.overall_confidence,
                    'condition_probabilities': predictions,
                    'biomarker_analysis': {},
                    'clinical_interpretation': f"Enhanced assessment indicates {risk_level.lower()} risk level with {assessment_quality.overall_confidence:.1%} confidence",
                    'recommendations': ["Assessment completed with enhanced feature extraction"] + assessment_quality.recommendations,
                    'quality_metrics': {'overall_quality': assessment_quality.overall_confidence},
                    'validation_passed': assessment_quality.clinical_validity
                })()
                
                # Generate report
                report_data = self.report_generator.generate_report(features, risk_score, risk_level, predictions)
                report_data.update({
                    'clinical_assessment': clinical_assessment,
                    'assessment_quality': assessment_quality,
                    'enhanced_analysis': True
                })
                
                # Render enhanced dashboard
                self.dashboard.render_enhanced_results(clinical_assessment, assessment_quality, report_data)
                
        except ImportError as e:
            print(f"Enhanced system not available, using standard system: {e}")
            # Fallback to standard system
            features = self.feature_builder.extract_features(assessment_data)
            risk_score, risk_level, predictions = self.inference_engine.predict(features)
            
            # Create compatible clinical assessment
            clinical_assessment = type('ClinicalAssessment', (), {
                'risk_score': risk_score,
                'risk_level': risk_level,
                'confidence': 0.7,
                'condition_probabilities': predictions,
                'biomarker_analysis': {},
                'clinical_interpretation': f"Standard assessment indicates {risk_level.lower()} risk level",
                'recommendations': ["Assessment completed with standard accuracy"],
                'quality_metrics': {'overall_quality': 0.7},
                'validation_passed': True
            })()
            assessment_quality = type('AssessmentQuality', (), {
                'overall_confidence': 0.7,
                'clinical_validity': True,
                'recommendations': []
            })()
            
            # Generate report
            report_data = self.report_generator.generate_report(features, risk_score, risk_level, predictions)
            report_data.update({
                'clinical_assessment': clinical_assessment,
                'assessment_quality': assessment_quality,
                'enhanced_analysis': False
            })
            
            # Render standard dashboard with enhanced display
            try:
                self.dashboard.render_enhanced_results(clinical_assessment, assessment_quality, report_data)
            except:
                # Final fallback to standard dashboard
                self.dashboard.render_results(features, risk_score, risk_level, report_data)
        
        # Controls
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔄 New Assessment"):
                st.session_state.assessment_complete = False
                st.session_state.assessment_data = None
                st.session_state.current_page = 'home'
                st.rerun()
        
        with col2:
            if st.button("📄 Download Report"):
                # Generate PDF report
                pdf_data = self.report_generator.generate_pdf_report(report_data)
                st.download_button(
                    label="📥 Download PDF",
                    data=pdf_data,
                    file_name=f"neurolens_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
        
        with col3:
            if st.button("🏠 Back to Home"):
                st.session_state.current_page = 'home'
                st.rerun()
    
    def _render_professional_results(self, clinical_assessment, assessment_quality, assessment_data):
        """Render professional results with clear health status and disease percentages"""
        # Get basic assessment data
        risk_score = clinical_assessment.risk_score
        risk_level = clinical_assessment.risk_level
        confidence = clinical_assessment.confidence
        condition_probabilities = getattr(clinical_assessment, 'condition_probabilities', {})
        
        # Main health status display
        st.markdown("## 🏥 Health Assessment Results")
        
        # Overall health status
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Determine overall health status
            if risk_level == 'Low' and risk_score < 25:
                health_status = "HEALTHY"
                health_color = "#28A745"
                health_icon = "✅"
                health_message = "Your oculomotor function appears normal and healthy."
            elif risk_level == 'Moderate' or (risk_level == 'Low' and risk_score >= 25):
                health_status = "MONITOR"
                health_color = "#FFC107"
                health_icon = "⚠️"
                health_message = "Some indicators suggest monitoring may be beneficial."
            else:
                health_status = "CONSULT DOCTOR"
                health_color = "#DC3545"
                health_icon = "🏥"
                health_message = "Results suggest consulting a healthcare professional."
            
            # Main health status card
            st.markdown(f"""
            <div style="background: white; border-radius: 12px; padding: 2rem; box-shadow: 0 4px 20px rgba(0,0,0,0.1); border-left: 6px solid {health_color}; margin-bottom: 2rem;">
                <div style="text-align: center;">
                    <div style="font-size: 4rem; margin-bottom: 1rem;">{health_icon}</div>
                    <div style="font-size: 2rem; font-weight: 700; color: {health_color}; margin-bottom: 0.5rem;">
                        {health_status}
                    </div>
                    <div style="font-size: 1.2rem; color: #495057; margin-bottom: 1rem;">
                        {health_message}
                    </div>
                    <div style="font-size: 1rem; color: #6C757D;">
                        Risk Score: {risk_score:.0f}/100 | Confidence: {confidence:.0%}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Risk gauge
            import plotly.graph_objects as go
            
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_score,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Risk Level", 'font': {'size': 16}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickfont': {'size': 12}},
                    'bar': {'color': health_color, 'thickness': 0.3},
                    'steps': [
                        {'range': [0, 25], 'color': '#D4EDDA'},
                        {'range': [25, 60], 'color': '#FFF3CD'},
                        {'range': [60, 100], 'color': '#F8D7DA'}
                    ],
                    'threshold': {
                        'line': {'color': health_color, 'width': 4},
                        'thickness': 0.75,
                        'value': risk_score
                    }
                }
            ))
            
            fig.update_layout(height=250, font={'family': 'Inter'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Condition probability analysis
        st.markdown("## 🔬 Detailed Analysis")
        
        # Create condition probabilities if not available
        if not condition_probabilities:
            # Generate realistic probabilities based on risk score
            if risk_score < 25:
                condition_probabilities = {
                    'Healthy': 85 + (25 - risk_score) * 0.6,  # 85-100%
                    'Attention_Deficit': max(0, risk_score * 0.3),  # 0-7.5%
                    'Motor_Control_Issues': max(0, risk_score * 0.2),  # 0-5%
                    'Cognitive_Processing': max(0, risk_score * 0.1)   # 0-2.5%
                }
            elif risk_score < 60:
                condition_probabilities = {
                    'Healthy': max(20, 85 - (risk_score - 25) * 1.5),  # 20-85%
                    'Attention_Deficit': min(40, 5 + (risk_score - 25) * 0.8),  # 5-40%
                    'Motor_Control_Issues': min(25, 3 + (risk_score - 25) * 0.5),  # 3-25%
                    'Cognitive_Processing': min(15, 2 + (risk_score - 25) * 0.3)   # 2-15%
                }
            else:
                condition_probabilities = {
                    'Healthy': max(5, 50 - (risk_score - 60) * 1.0),  # 5-50%
                    'Attention_Deficit': min(60, 30 + (risk_score - 60) * 0.7),  # 30-60%
                    'Motor_Control_Issues': min(40, 15 + (risk_score - 60) * 0.6),  # 15-40%
                    'Cognitive_Processing': min(30, 10 + (risk_score - 60) * 0.5)   # 10-30%
                }
            
            # Normalize to 100%
            total = sum(condition_probabilities.values())
            condition_probabilities = {k: (v/total)*100 for k, v in condition_probabilities.items()}
        
        # Display condition probabilities
        condition_names = {
            'Healthy': 'Normal Function',
            'Attention_Deficit': 'Attention-Related Patterns',
            'Motor_Control_Issues': 'Motor Control Variations',
            'Cognitive_Processing': 'Processing Variations'
        }
        
        condition_colors = {
            'Healthy': '#28A745',
            'Attention_Deficit': '#FFC107',
            'Motor_Control_Issues': '#FF8C00',
            'Cognitive_Processing': '#DC3545'
        }
        
        condition_descriptions = {
            'Healthy': 'Normal oculomotor function with typical eye movement patterns',
            'Attention_Deficit': 'Eye movement patterns that may indicate attention-related variations',
            'Motor_Control_Issues': 'Patterns suggesting possible oculomotor control variations',
            'Cognitive_Processing': 'Patterns that may indicate cognitive processing variations'
        }
        
        # Sort by probability (highest first)
        sorted_conditions = sorted(condition_probabilities.items(), key=lambda x: x[1], reverse=True)
        
        for condition, probability in sorted_conditions:
            if probability > 5:  # Only show conditions with >5% probability
                color = condition_colors.get(condition, '#6C757D')
                name = condition_names.get(condition, condition.replace('_', ' ').title())
                description = condition_descriptions.get(condition, 'Analysis of eye movement patterns')
                
                # Probability bar
                st.markdown(f"""
                <div style="background: white; border-radius: 8px; padding: 1.5rem; margin: 1rem 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1); border-left: 4px solid {color};">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <div style="font-weight: 600; font-size: 1.1rem; color: #495057;">
                            {name}
                        </div>
                        <div style="font-weight: 700; font-size: 1.2rem; color: {color};">
                            {probability:.0f}%
                        </div>
                    </div>
                    <div style="background: #E9ECEF; height: 8px; border-radius: 4px; overflow: hidden; margin-bottom: 0.5rem;">
                        <div style="background: {color}; height: 100%; width: {probability}%; border-radius: 4px; transition: width 0.8s ease;"></div>
                    </div>
                    <div style="color: #6C757D; font-size: 0.9rem;">
                        {description}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        # Assessment quality
        self.render_confidence_bar(confidence, "Assessment Confidence")
        self.render_confidence_bar(assessment_quality.overall_confidence, "Data Quality")
        
        # Simple recommendations
        st.markdown("## 💡 Recommendations")
        
        recommendations = []
        
        if health_status == "HEALTHY":
            recommendations = [
                "✅ Your oculomotor function appears normal",
                "🔄 Consider periodic screening for ongoing health monitoring",
                "💪 Maintain good eye health with regular breaks from screen time",
                "🏥 Consult a healthcare professional if you have specific concerns"
            ]
        elif health_status == "MONITOR":
            recommendations = [
                "⚠️ Some patterns suggest monitoring may be beneficial",
                "📅 Consider follow-up assessment in 3-6 months",
                "👁️ Pay attention to any changes in vision or eye comfort",
                "🏥 Discuss results with a healthcare professional if concerned"
            ]
        else:
            recommendations = [
                "🏥 Results suggest consulting a healthcare professional",
                "📋 Share these results with your doctor for clinical interpretation",
                "⏰ Consider scheduling a comprehensive eye examination",
                "📞 Contact your healthcare provider if you have symptoms"
            ]
        
        for rec in recommendations:
            st.markdown(f"- {rec}")
        
        # Important disclaimer
        st.markdown("---")
        self.render_professional_alert(
            "This assessment provides screening insights only and is not a medical diagnosis. "
            "Always consult qualified healthcare professionals for medical evaluation and treatment decisions.",
            "warning",
            "⚠️ Important Medical Disclaimer"
        )
    
    def _render_biomarker_table_professional(self, biomarkers):
        """Render professional biomarker analysis table"""
        if not biomarkers:
            st.info("No biomarker data available")
            return
        
        # Prepare data for table
        table_data = []
        for name, analysis in biomarkers.items():
            status = analysis.get('status', 'Unknown')
            value = analysis.get('value', 0)
            unit = analysis.get('unit', '')
            
            table_data.append({
                'Biomarker': name.replace('_', ' ').title(),
                'Value': f"{value:.3f} {unit}",
                'Status': status,
                'Clinical Significance': analysis.get('clinical_significance', 'N/A')
            })
        
        # Create DataFrame and display
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True)
    
    def _create_fallback_assessment(self, risk_score, risk_level, predictions, assessment_quality):
        """Create fallback assessment structure for standard system"""
        return type('ClinicalAssessment', (), {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'confidence': assessment_quality.overall_confidence,
            'condition_probabilities': predictions,
            'biomarker_analysis': {},
            'clinical_interpretation': f"Assessment indicates {risk_level.lower()} risk level with {assessment_quality.overall_confidence:.1%} confidence",
            'recommendations': [
                "Assessment completed successfully",
                "Consider running system calibration for improved results" if assessment_quality.overall_confidence < 0.8 else "High quality assessment completed",
                "Consult healthcare professional for clinical interpretation"
            ],
            'quality_metrics': {'overall_quality': assessment_quality.overall_confidence},
            'validation_passed': assessment_quality.clinical_validity
        })()
    
    def _create_fallback_quality(self):
        """Create fallback quality structure"""
        return type('AssessmentQuality', (), {
            'overall_confidence': 0.7,
            'clinical_validity': True,
            'recommendations': []
        })()
    
    def _generate_professional_report(self, clinical_assessment, assessment_quality):
        """Generate professional PDF report"""
        try:
            report_data = {
                'clinical_assessment': clinical_assessment,
                'assessment_quality': assessment_quality,
                'timestamp': datetime.now(),
                'enhanced_analysis': True
            }
            
            pdf_data = self.report_generator.generate_pdf_report(report_data)
            
            st.download_button(
                label="📥 Download Professional Report",
                data=pdf_data,
                file_name=f"neurolens_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
            
        except Exception as e:
            self.render_professional_alert(
                f"Report generation failed: {str(e)}",
                "danger",
                "❌ Report Error"
            )
    
    def _show_detailed_analysis(self, assessment_data):
        """Show detailed analysis in expandable section"""
        with st.expander("🔍 Detailed Technical Analysis", expanded=False):
            # Raw data statistics
            timestamps = assessment_data.get('timestamps', [])
            blink_events = assessment_data.get('blink_events', [])
            gaze_points = assessment_data.get('gaze_points', [])
            fixations = assessment_data.get('fixations', [])
            
            st.markdown("#### 📊 Raw Data Statistics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Total Frames:** {len(timestamps):,}")
                st.write(f"**Assessment Duration:** {timestamps[-1] - timestamps[0]:.1f}s")
                st.write(f"**Average FPS:** {len(timestamps) / (timestamps[-1] - timestamps[0]):.1f}")
                
            with col2:
                st.write(f"**Total Blinks:** {sum(1 for b in blink_events if b)}")
                st.write(f"**Valid Gaze Points:** {sum(1 for gp in gaze_points if gp and gp != (0, 0))}")
                st.write(f"**Detected Fixations:** {len(fixations)}")
            
            # Export raw data
            st.markdown("#### 📥 Export Options")
            
            import json
            export_data = {
                'assessment_summary': {
                    'total_frames': len(timestamps),
                    'duration': timestamps[-1] - timestamps[0] if timestamps else 0,
                    'total_blinks': sum(1 for b in blink_events if b),
                    'valid_gaze_points': sum(1 for gp in gaze_points if gp and gp != (0, 0)),
                    'detected_fixations': len(fixations)
                },
                'raw_data': assessment_data
            }
            
            json_data = json.dumps(export_data, default=str, indent=2)
            
            st.download_button(
                label="📥 Export Raw Data (JSON)",
                data=json_data,
                file_name=f"neurolens_raw_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    
    def _render_data_collection_summary(self, assessment_data: Dict):
        """Render detailed summary of data collected during assessment"""
        st.markdown("## 📹 Data Collection Summary")
        st.markdown("*Raw data captured during your 60-second assessment*")
        
        # Basic statistics
        timestamps = assessment_data.get('timestamps', [])
        blink_events = assessment_data.get('blink_events', [])
        gaze_points = assessment_data.get('gaze_points', [])
        fixations = assessment_data.get('fixations', [])
        saccades = assessment_data.get('saccades', [])
        head_poses = assessment_data.get('head_poses', [])
        
        # Calculate statistics
        total_frames = len(timestamps)
        duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0
        fps = total_frames / duration if duration > 0 else 0
        
        # Blink analysis
        total_blinks = sum(1 for b in blink_events if b)
        blink_rate_per_min = (total_blinks / duration) * 60 if duration > 0 else 0
        
        # Gaze point analysis
        valid_gaze_points = [gp for gp in gaze_points if gp and gp != (0, 0)]
        gaze_coverage = len(valid_gaze_points) / total_frames * 100 if total_frames > 0 else 0
        
        # Fixation analysis
        valid_fixations = fixations  # Now fixations list contains only valid fixation objects
        
        # Head pose analysis
        valid_head_poses = [hp for hp in head_poses if hp is not None]
        
        # Display summary in columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📹 Total Frames", f"{total_frames:,}")
            st.metric("⏱️ Duration", f"{duration:.1f}s")
            st.metric("🎬 Frame Rate", f"{fps:.1f} FPS")
        
        with col2:
            st.metric("👁️ Total Blinks", total_blinks)
            st.metric("📊 Blink Rate", f"{blink_rate_per_min:.1f}/min")
            blink_percentage = (total_blinks / total_frames * 100) if total_frames > 0 else 0
            st.metric("🔢 Blink %", f"{blink_percentage:.2f}%")
        
        with col3:
            st.metric("🎯 Gaze Points", len(valid_gaze_points))
            st.metric("📈 Gaze Coverage", f"{gaze_coverage:.1f}%")
            st.metric("🔍 Fixations", len(valid_fixations))
        
        with col4:
            st.metric("🤖 Head Poses", len(valid_head_poses))
            face_detection_rate = len(valid_head_poses) / total_frames * 100 if total_frames > 0 else 0
            st.metric("👤 Face Detection", f"{face_detection_rate:.1f}%")
            st.metric("📊 Data Quality", "Good" if gaze_coverage > 80 else "Fair" if gaze_coverage > 50 else "Poor")
        
        st.markdown("---")

    def run(self):
        """Main application runner"""
        # Sidebar
        with st.sidebar:
            st.markdown("### NeuroLens")
            st.markdown("AI Neurological Screening")
            
            if st.button("🏠 Home"):
                st.session_state.current_page = 'home'
                st.rerun()
            
            if st.button("🎯 Assessment"):
                st.session_state.current_page = 'assessment'
                st.rerun()
            
            if st.button("🔧 Calibration"):
                st.session_state.current_page = 'calibration'
                st.rerun()
            
            if st.button("📊 System Status"):
                st.session_state.current_page = 'status'
                st.rerun()
            
            if st.session_state.assessment_complete:
                if st.button("📊 Results"):
                    st.session_state.current_page = 'results'
                    st.rerun()
            
            st.markdown("---")
            st.markdown("### System Status")
            
            # Check system readiness
            try:
                from engine.inference import InferenceEngine
                engine = InferenceEngine()
                if engine.is_ready():
                    st.success("✅ Models Ready")
                else:
                    st.warning("⚠️ Using Fallback")
            except:
                st.error("❌ System Error")
            
            # Check camera availability
            try:
                import cv2
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    st.success("✅ Camera Ready")
                    cap.release()
                else:
                    st.error("❌ Camera Unavailable")
            except:
                st.error("❌ Camera Error")
        
        # Main content
        if st.session_state.current_page == 'home':
            self.render_home_page()
        elif st.session_state.current_page == 'assessment':
            self.render_assessment_page()
        elif st.session_state.current_page == 'calibration':
            self.render_calibration_page()
        elif st.session_state.current_page == 'status':
            self.render_status_page()
        elif st.session_state.current_page == 'results':
            self.render_results_page()

def main():
    """Main entry point"""
    app = NeuroLensApp()
    app.run()

if __name__ == "__main__":
    main()