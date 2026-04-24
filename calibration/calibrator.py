"""
NeuroLens Calibration System
Calibrates the system for individual users and environmental conditions
"""

import cv2
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
import streamlit as st
from vision.gaze_tracker import GazeTracker
from biomarkers.feature_builder import FeatureBuilder

class NeuroLensCalibrator:
    """Calibration system for NeuroLens"""
    
    def __init__(self):
        self.gaze_tracker = GazeTracker()
        self.feature_builder = FeatureBuilder()
        self.calibration_data = {}
    
    def run_blink_calibration(self, duration: int = 30) -> Dict[str, float]:
        """Calibrate blink detection threshold"""
        st.markdown("### 👁️ Blink Calibration")
        st.info("Please blink normally for 30 seconds. We'll calibrate the blink detection threshold.")
        
        if not st.button("Start Blink Calibration"):
            return {}
        
        # Collect blink data
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access camera")
            return {}
        
        start_time = time.time()
        ear_values = []
        blink_events = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                continue
            
            results = self.gaze_tracker.process_frame(frame)
            if results and 'ear' in results:
                ear_values.append(results['ear'])
                
                # Simple blink detection for calibration
                if results['ear'] < 0.25:  # Default threshold
                    blink_events.append(True)
                else:
                    blink_events.append(False)
            
            # Update progress
            elapsed = time.time() - start_time
            progress = min(elapsed / duration, 1.0)  # Ensure progress doesn't exceed 1.0
            progress_bar.progress(progress)
            status_text.text(f"Calibrating... {elapsed:.1f}s / {duration}s")
        
        cap.release()
        
        # Analyze collected data
        if len(ear_values) > 100:  # Minimum data points
            ear_array = np.array(ear_values)
            
            # Calculate statistics
            mean_ear = np.mean(ear_array)
            std_ear = np.std(ear_array)
            min_ear = np.min(ear_array)
            
            # Adaptive threshold: mean - 2*std or minimum value, whichever is higher
            adaptive_threshold = max(mean_ear - 2 * std_ear, min_ear * 1.1)
            adaptive_threshold = min(adaptive_threshold, 0.3)  # Cap at reasonable maximum
            
            # Count blinks with different thresholds
            blink_count_default = sum(ear < 0.25 for ear in ear_values)
            blink_count_adaptive = sum(ear < adaptive_threshold for ear in ear_values)
            
            calibration_results = {
                'mean_ear': mean_ear,
                'std_ear': std_ear,
                'min_ear': min_ear,
                'adaptive_threshold': adaptive_threshold,
                'blink_count_default': blink_count_default,
                'blink_count_adaptive': blink_count_adaptive,
                'blink_rate_default': (blink_count_default / duration) * 60,
                'blink_rate_adaptive': (blink_count_adaptive / duration) * 60
            }
            
            st.success("✅ Blink calibration completed!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Default Threshold", "0.25")
                st.metric("Blinks Detected", blink_count_default)
                st.metric("Blink Rate", f"{calibration_results['blink_rate_default']:.1f}/min")
            
            with col2:
                st.metric("Adaptive Threshold", f"{adaptive_threshold:.3f}")
                st.metric("Blinks Detected", blink_count_adaptive)
                st.metric("Blink Rate", f"{calibration_results['blink_rate_adaptive']:.1f}/min")
            
            # Recommend threshold
            if 10 <= calibration_results['blink_rate_adaptive'] <= 25:
                st.success(f"✅ Recommended threshold: {adaptive_threshold:.3f}")
                return {'blink_threshold': adaptive_threshold}
            else:
                st.warning("⚠️ Using default threshold (0.25)")
                return {'blink_threshold': 0.25}
        
        else:
            st.error("❌ Insufficient data collected for calibration")
            return {}
    
    def run_gaze_calibration(self, duration: int = 20) -> Dict[str, float]:
        """Calibrate gaze tracking accuracy"""
        st.markdown("### 🎯 Gaze Calibration")
        st.info("Please look at the center of the screen for 20 seconds to calibrate gaze tracking.")
        
        if not st.button("Start Gaze Calibration"):
            return {}
        
        # Show calibration target
        target_placeholder = st.empty()
        
        # Collect gaze data
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access camera")
            return {}
        
        start_time = time.time()
        gaze_points = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Display calibration target
        target_placeholder.markdown("""
        <div style='text-align: center; padding: 100px;'>
            <div style='width: 50px; height: 50px; background-color: red; border-radius: 50%; 
                        margin: 0 auto; border: 3px solid white; box-shadow: 0 0 20px rgba(255,0,0,0.5);'></div>
            <p style='margin-top: 20px; font-size: 18px;'>Look at the red dot</p>
        </div>
        """, unsafe_allow_html=True)
        
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                continue
            
            results = self.gaze_tracker.process_frame(frame)
            if results and results.get('gaze_point'):
                gaze_points.append(results['gaze_point'])
            
            # Update progress
            elapsed = time.time() - start_time
            progress = min(elapsed / duration, 1.0)  # Ensure progress doesn't exceed 1.0
            progress_bar.progress(progress)
            status_text.text(f"Calibrating gaze... {elapsed:.1f}s / {duration}s")
        
        cap.release()
        target_placeholder.empty()
        
        # Analyze gaze data
        if len(gaze_points) > 50:
            gaze_array = np.array(gaze_points)
            
            # Calculate gaze statistics
            mean_x = np.mean(gaze_array[:, 0])
            mean_y = np.mean(gaze_array[:, 1])
            std_x = np.std(gaze_array[:, 0])
            std_y = np.std(gaze_array[:, 1])
            
            # Calculate fixation stability
            distances = []
            for point in gaze_points:
                dist = np.sqrt((point[0] - mean_x)**2 + (point[1] - mean_y)**2)
                distances.append(dist)
            
            mean_distance = np.mean(distances)
            stability_score = 1.0 / (1.0 + mean_distance / 100)  # Normalized stability
            
            calibration_results = {
                'mean_gaze_x': mean_x,
                'mean_gaze_y': mean_y,
                'gaze_std_x': std_x,
                'gaze_std_y': std_y,
                'mean_distance_from_center': mean_distance,
                'stability_score': stability_score,
                'fixation_threshold': max(mean_distance * 1.5, 20)  # Adaptive threshold
            }
            
            st.success("✅ Gaze calibration completed!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Gaze Stability", f"{stability_score:.3f}")
                st.metric("Average Deviation", f"{mean_distance:.1f} pixels")
            
            with col2:
                st.metric("Std X", f"{std_x:.1f}")
                st.metric("Std Y", f"{std_y:.1f}")
            
            return {
                'fixation_threshold': calibration_results['fixation_threshold'],
                'gaze_stability_baseline': stability_score
            }
        
        else:
            st.error("❌ Insufficient gaze data collected")
            return {}
    
    def run_lighting_check(self) -> Dict[str, Any]:
        """Check lighting conditions and face detection quality"""
        st.markdown("### 💡 Lighting & Face Detection Check")
        st.info("We'll check if your lighting conditions are optimal for eye tracking.")
        
        if not st.button("Start Lighting Check"):
            return {}
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot access camera")
            return {}
        
        # Collect frames for analysis
        frames_to_analyze = 30
        face_detection_count = 0
        brightness_values = []
        contrast_values = []
        
        progress_bar = st.progress(0)
        camera_feed = st.empty()
        
        for i in range(frames_to_analyze):
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            camera_feed.image(frame_rgb, caption="Analyzing lighting conditions...")
            
            # Analyze frame
            results = self.gaze_tracker.process_frame(frame)
            if results and results.get('face_detected', False):
                face_detection_count += 1
            
            # Calculate brightness and contrast
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            contrast = np.std(gray)
            
            brightness_values.append(brightness)
            contrast_values.append(contrast)
            
            progress_bar.progress(min((i + 1) / frames_to_analyze, 1.0))
            time.sleep(0.1)
        
        cap.release()
        camera_feed.empty()
        
        # Analyze results
        face_detection_rate = face_detection_count / frames_to_analyze
        avg_brightness = np.mean(brightness_values)
        avg_contrast = np.mean(contrast_values)
        
        # Determine quality scores
        brightness_score = self._score_brightness(avg_brightness)
        contrast_score = self._score_contrast(avg_contrast)
        face_detection_score = face_detection_rate
        
        overall_score = (brightness_score + contrast_score + face_detection_score) / 3
        
        st.markdown("### 📊 Lighting Analysis Results")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Face Detection Rate", f"{face_detection_rate:.1%}")
            if face_detection_rate > 0.8:
                st.success("✅ Excellent face detection")
            elif face_detection_rate > 0.6:
                st.warning("⚠️ Good face detection")
            else:
                st.error("❌ Poor face detection")
        
        with col2:
            st.metric("Brightness Score", f"{brightness_score:.2f}")
            if brightness_score > 0.8:
                st.success("✅ Good lighting")
            elif brightness_score > 0.6:
                st.warning("⚠️ Acceptable lighting")
            else:
                st.error("❌ Poor lighting")
        
        with col3:
            st.metric("Contrast Score", f"{contrast_score:.2f}")
            if contrast_score > 0.8:
                st.success("✅ Good contrast")
            elif contrast_score > 0.6:
                st.warning("⚠️ Acceptable contrast")
            else:
                st.error("❌ Poor contrast")
        
        # Provide recommendations
        recommendations = []
        if brightness_score < 0.7:
            if avg_brightness < 80:
                recommendations.append("💡 Increase lighting - your environment is too dark")
            else:
                recommendations.append("🔆 Reduce lighting - your environment is too bright")
        
        if contrast_score < 0.7:
            recommendations.append("🎭 Improve contrast - avoid backlighting or shadows on your face")
        
        if face_detection_rate < 0.8:
            recommendations.append("👤 Position yourself clearly in front of the camera")
            recommendations.append("📏 Maintain 50-70cm distance from the camera")
        
        if recommendations:
            st.markdown("### 💡 Recommendations")
            for rec in recommendations:
                st.markdown(f"• {rec}")
        else:
            st.success("🎉 Your setup looks great for eye tracking!")
        
        return {
            'face_detection_rate': face_detection_rate,
            'brightness_score': brightness_score,
            'contrast_score': contrast_score,
            'overall_quality_score': overall_score,
            'recommendations': recommendations
        }
    
    def _score_brightness(self, brightness: float) -> float:
        """Score brightness on a 0-1 scale"""
        # Optimal brightness range: 80-180
        if 80 <= brightness <= 180:
            return 1.0
        elif 60 <= brightness <= 200:
            return 0.8
        elif 40 <= brightness <= 220:
            return 0.6
        else:
            return 0.3
    
    def _score_contrast(self, contrast: float) -> float:
        """Score contrast on a 0-1 scale"""
        # Optimal contrast range: 30-80
        if 30 <= contrast <= 80:
            return 1.0
        elif 20 <= contrast <= 100:
            return 0.8
        elif 15 <= contrast <= 120:
            return 0.6
        else:
            return 0.3
    
    def run_full_calibration(self) -> Dict[str, Any]:
        """Run complete calibration sequence"""
        st.markdown("# 🔧 NeuroLens System Calibration")
        st.markdown("This calibration will optimize the system for your specific conditions.")
        
        calibration_results = {}
        
        # Step 1: Lighting check
        st.markdown("## Step 1: Environment Check")
        lighting_results = self.run_lighting_check()
        calibration_results.update(lighting_results)
        
        if lighting_results.get('overall_quality_score', 0) < 0.6:
            st.warning("⚠️ Please improve your lighting conditions before continuing.")
            return calibration_results
        
        st.markdown("---")
        
        # Step 2: Blink calibration
        st.markdown("## Step 2: Blink Detection Calibration")
        blink_results = self.run_blink_calibration()
        calibration_results.update(blink_results)
        
        st.markdown("---")
        
        # Step 3: Gaze calibration
        st.markdown("## Step 3: Gaze Tracking Calibration")
        gaze_results = self.run_gaze_calibration()
        calibration_results.update(gaze_results)
        
        # Save calibration results
        if calibration_results:
            st.success("🎉 Calibration completed successfully!")
            st.json(calibration_results)
            
            # Update system configuration
            from config.settings import config
            config.update_from_calibration(calibration_results)
        
        return calibration_results