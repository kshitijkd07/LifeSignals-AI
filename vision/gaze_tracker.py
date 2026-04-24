"""
Real-time gaze tracking using MediaPipe FaceMesh
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Optional, Tuple, List
import math

class GazeTracker:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize face mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmark indices (MediaPipe FaceMesh) - Using correct eye contour points
        # Left eye landmarks (from user's perspective)
        self.LEFT_EYE_INDICES = [
            33,   # Left corner
            7,    # Top 1
            163,  # Top 2  
            144,  # Top 3
            145,  # Top 4
            153,  # Top 5
            154,  # Top 6
            155,  # Right corner
            133,  # Bottom 1
            173,  # Bottom 2
            157,  # Bottom 3
            158,  # Bottom 4
            159,  # Bottom 5
            160,  # Bottom 6
            161,  # Bottom 7
            246   # Bottom 8
        ]
        
        # Right eye landmarks (from user's perspective)  
        self.RIGHT_EYE_INDICES = [
            362,  # Right corner
            382,  # Top 1
            381,  # Top 2
            380,  # Top 3
            374,  # Top 4
            373,  # Top 5
            390,  # Top 6
            249,  # Left corner
            263,  # Bottom 1
            466,  # Bottom 2
            388,  # Bottom 3
            387,  # Bottom 4
            386,  # Bottom 5
            385,  # Bottom 6
            384,  # Bottom 7
            398   # Bottom 8
        ]
        
        # Simplified eye landmarks for EAR calculation (6 key points)
        self.LEFT_EYE_EAR_INDICES = [33, 160, 158, 133, 153, 144]  # outer, top, top, bottom, bottom, outer
        self.RIGHT_EYE_EAR_INDICES = [362, 385, 387, 263, 373, 380]  # outer, top, top, bottom, bottom, outer
        
        # Iris landmarks
        self.LEFT_IRIS_INDICES = [474, 475, 476, 477]
        self.RIGHT_IRIS_INDICES = [469, 470, 471, 472]
        
        # Previous frame data for motion analysis
        self.prev_gaze_point = None
        self.prev_timestamp = None
        self.blink_threshold = 0.3  # Increased from 0.25 to be less sensitive
        self.fixation_threshold = 30  # pixels
        self.fixation_duration_threshold = 0.1  # seconds
        
        # Tracking variables
        self.current_fixation_start = None
        self.current_fixation_point = None
        self.saccade_velocity = 0
        
        # Blink detection variables
        self.ear_history = []
        self.ear_history_size = 15  # Keep more history for stability
        self.blink_frames = []  # Track consecutive blink frames
        self.min_blink_frames = 2  # Minimum frames for a valid blink
        self.max_blink_frames = 10  # Maximum frames for a valid blink
        self.frames_since_last_blink = 0
        self.min_frames_between_blinks = 5  # Minimum gap between blinks
        
    def _detect_blink_adaptive(self, current_ear: float) -> bool:
        """Adaptive blink detection using EAR history"""
        if current_ear <= 0:
            return False
        
        # If we don't have enough history, use conservative threshold
        if len(self.ear_history) < 10:  # Need more history for stability
            # Use conservative threshold initially
            return current_ear < 0.2  # Much lower threshold
        
        # Calculate adaptive threshold based on recent EAR values
        recent_ears = self.ear_history[-10:]  # Use more history for stability
        mean_ear = np.mean(recent_ears)
        std_ear = np.std(recent_ears)
        min_ear = np.min(recent_ears)
        
        # Conservative adaptive threshold - only detect significant drops
        # Use minimum EAR as baseline, not mean
        baseline_ear = max(min_ear, mean_ear - 2 * std_ear)
        adaptive_threshold = baseline_ear * 0.7  # 30% below baseline
        
        # Ensure threshold is reasonable (not too high)
        adaptive_threshold = max(0.1, min(0.25, adaptive_threshold))
        
        # Only detect very obvious blinks - significant drop AND low absolute value
        significant_drop = current_ear < (mean_ear * 0.6)  # 40% drop from mean
        low_absolute = current_ear < 0.2  # Absolute low threshold
        
        # Blink detected only if BOTH conditions are met
        blink_detected = significant_drop and low_absolute
        
        return blink_detected
    
    def _detect_blink_with_duration_filter(self, current_ear: float) -> bool:
        """Blink detection with duration filtering to avoid false positives"""
        
        # First check if this frame looks like a blink
        potential_blink = self._detect_blink_adaptive(current_ear)
        
        # Track consecutive blink frames
        if potential_blink:
            self.blink_frames.append(current_ear)
        else:
            # If we have accumulated blink frames, check if it's a valid blink
            if len(self.blink_frames) > 0:
                valid_blink = self._validate_blink_sequence()
                self.blink_frames = []  # Reset
                
                if valid_blink and self.frames_since_last_blink >= self.min_frames_between_blinks:
                    self.frames_since_last_blink = 0
                    return True
            
            # Not a blink frame
            self.frames_since_last_blink += 1
        
        return False
    
    def _validate_blink_sequence(self) -> bool:
        """Validate if a sequence of low EAR values represents a real blink"""
        if len(self.blink_frames) < self.min_blink_frames:
            return False  # Too short to be a blink
        
        if len(self.blink_frames) > self.max_blink_frames:
            return False  # Too long to be a blink
        
        # Check if EAR values show a blink pattern (decrease then increase)
        if len(self.blink_frames) >= 3:
            # Simple pattern: should have lowest values in the middle
            min_idx = np.argmin(self.blink_frames)
            middle_range = len(self.blink_frames) // 3
            
            # Minimum should be in the middle third
            if middle_range <= min_idx <= len(self.blink_frames) - middle_range:
                return True
        
        # For shorter sequences, just check if values are consistently low
        avg_ear = np.mean(self.blink_frames)
        return avg_ear < 0.18  # Very low average EAR
    
    def _get_current_adaptive_threshold(self) -> float:
        """Get the current adaptive threshold for debugging"""
        if len(self.ear_history) < 5:
            return self.blink_threshold
        
        recent_ears = self.ear_history[-5:]
        mean_ear = np.mean(recent_ears)
        std_ear = np.std(recent_ears)
        return max(0.15, min(0.35, mean_ear - 2 * std_ear))
    
    def get_eye_aspect_ratio(self, eye_landmarks: List[Tuple[float, float]]) -> float:
        """Calculate Eye Aspect Ratio (EAR) for blink detection"""
        if len(eye_landmarks) < 6:
            return 0.0
        
        try:
            # Convert to numpy array for easier calculation
            points = np.array(eye_landmarks)
            
            # Vertical distances (using more points for better accuracy)
            # Top and bottom of eye
            A = np.linalg.norm(points[1] - points[5])  # Top-bottom 1
            B = np.linalg.norm(points[2] - points[4])  # Top-bottom 2
            
            # Horizontal distance (eye width)
            C = np.linalg.norm(points[0] - points[3])  # Left-right corners
            
            # EAR calculation - if eye is closed, A and B approach 0, making EAR small
            if C == 0:
                return 0.0
            
            ear = (A + B) / (2.0 * C)
            
            # Ensure reasonable range (typical EAR values are 0.1-0.4)
            ear = max(0.0, min(1.0, ear))
            
            return ear
            
        except Exception as e:
            print(f"Error calculating EAR: {e}")
            return 0.0
    
    def extract_eye_landmarks(self, landmarks, indices: List[int], frame_shape: Tuple[int, int]) -> List[Tuple[float, float]]:
        """Extract eye landmarks from face mesh"""
        height, width = frame_shape[:2]
        eye_points = []
        
        for idx in indices:
            if idx < len(landmarks.landmark):
                landmark = landmarks.landmark[idx]
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                eye_points.append((x, y))
        
        return eye_points
    
    def get_iris_center(self, landmarks, iris_indices: List[int], frame_shape: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        """Get iris center from iris landmarks"""
        height, width = frame_shape[:2]
        iris_points = []
        
        for idx in iris_indices:
            if idx < len(landmarks.landmark):
                landmark = landmarks.landmark[idx]
                x = landmark.x * width
                y = landmark.y * height
                iris_points.append((x, y))
        
        if len(iris_points) >= 4:
            # Calculate center as mean of iris points
            center_x = np.mean([p[0] for p in iris_points])
            center_y = np.mean([p[1] for p in iris_points])
            return (center_x, center_y)
        
        return None
    
    def calculate_gaze_point(self, left_iris: Optional[Tuple[float, float]], 
                           right_iris: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        """Calculate gaze point from iris positions"""
        if left_iris is None or right_iris is None:
            return None
        
        # Simple gaze estimation - average of both iris centers
        gaze_x = (left_iris[0] + right_iris[0]) / 2
        gaze_y = (left_iris[1] + right_iris[1]) / 2
        
        return (gaze_x, gaze_y)
    
    def detect_fixation(self, gaze_point: Tuple[float, float], timestamp: float) -> Optional[Dict]:
        """Detect fixation events with improved accuracy"""
        if gaze_point is None:
            return None
            
        if self.prev_gaze_point is None:
            self.prev_gaze_point = gaze_point
            self.current_fixation_start = timestamp
            self.current_fixation_point = gaze_point
            print(f"DEBUG: Starting first fixation at {timestamp:.3f}s, point: {gaze_point}")
            return None
        
        # Calculate distance from previous gaze point
        try:
            distance = np.linalg.norm(np.array(gaze_point) - np.array(self.prev_gaze_point))
        except:
            distance = 0
        
        # More sensitive fixation detection - smaller threshold
        fixation_threshold = 25  # pixels
        
        if distance < fixation_threshold:
            # Continuing fixation or starting new one
            if self.current_fixation_start is None:
                self.current_fixation_start = timestamp
                self.current_fixation_point = gaze_point
                print(f"DEBUG: Starting new fixation at {timestamp:.3f}s, point: {gaze_point}")
        else:
            # Movement detected - end current fixation if it exists
            if self.current_fixation_start is not None:
                fixation_duration = timestamp - self.current_fixation_start
                
                # Lower minimum duration for fixation (more sensitive)
                if fixation_duration >= 0.08:  # 80ms minimum
                    # Calculate stability during fixation
                    stability = max(0.1, 1.0 / (1.0 + distance / 20.0))  # Better stability calculation
                    
                    fixation_data = {
                        'start_time': self.current_fixation_start,
                        'end_time': timestamp,
                        'duration': fixation_duration,
                        'center': self.current_fixation_point,
                        'stability': stability
                    }
                    
                    print(f"DEBUG: Fixation completed! Duration: {fixation_duration:.3f}s, Center: {self.current_fixation_point}, Stability: {stability:.3f}")
                    
                    # Reset for next fixation
                    self.current_fixation_start = timestamp
                    self.current_fixation_point = gaze_point
                    self.prev_gaze_point = gaze_point
                    
                    return fixation_data
                else:
                    # Too short, reset
                    print(f"DEBUG: Fixation too short ({fixation_duration:.3f}s), resetting")
                    self.current_fixation_start = timestamp
                    self.current_fixation_point = gaze_point
            else:
                # Start new potential fixation
                self.current_fixation_start = timestamp
                self.current_fixation_point = gaze_point
                print(f"DEBUG: Starting potential fixation at {timestamp:.3f}s after movement")
        
        self.prev_gaze_point = gaze_point
        return None
    
    def calculate_saccade_velocity(self, gaze_point: Tuple[float, float], timestamp: float) -> float:
        """Calculate saccade velocity"""
        if self.prev_gaze_point is None or self.prev_timestamp is None:
            self.prev_gaze_point = gaze_point
            self.prev_timestamp = timestamp
            return 0.0
        
        # Calculate angular displacement
        distance = np.linalg.norm(np.array(gaze_point) - np.array(self.prev_gaze_point))
        time_diff = timestamp - self.prev_timestamp
        
        if time_diff > 0:
            velocity = distance / time_diff  # pixels per second
            self.saccade_velocity = velocity
        
        self.prev_gaze_point = gaze_point
        self.prev_timestamp = timestamp
        
        return self.saccade_velocity
    
    def get_head_pose(self, landmarks, frame_shape: Tuple[int, int]) -> Optional[Dict]:
        """Estimate head pose from facial landmarks"""
        height, width = frame_shape[:2]
        
        # Key facial points for pose estimation
        nose_tip = landmarks.landmark[1]
        chin = landmarks.landmark[175]
        left_eye_corner = landmarks.landmark[33]
        right_eye_corner = landmarks.landmark[263]
        left_mouth_corner = landmarks.landmark[61]
        right_mouth_corner = landmarks.landmark[291]
        
        # Convert to pixel coordinates
        points_2d = np.array([
            [nose_tip.x * width, nose_tip.y * height],
            [chin.x * width, chin.y * height],
            [left_eye_corner.x * width, left_eye_corner.y * height],
            [right_eye_corner.x * width, right_eye_corner.y * height],
            [left_mouth_corner.x * width, left_mouth_corner.y * height],
            [right_mouth_corner.x * width, right_mouth_corner.y * height]
        ], dtype=np.float64)
        
        # 3D model points
        points_3d = np.array([
            [0.0, 0.0, 0.0],          # Nose tip
            [0.0, -330.0, -65.0],     # Chin
            [-225.0, 170.0, -135.0],  # Left eye corner
            [225.0, 170.0, -135.0],   # Right eye corner
            [-150.0, -150.0, -125.0], # Left mouth corner
            [150.0, -150.0, -125.0]   # Right mouth corner
        ], dtype=np.float64)
        
        # Camera matrix (approximate)
        focal_length = width
        center = (width / 2, height / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Distortion coefficients
        dist_coeffs = np.zeros((4, 1))
        
        try:
            # Solve PnP
            success, rotation_vector, translation_vector = cv2.solvePnP(
                points_3d, points_2d, camera_matrix, dist_coeffs
            )
            
            if success:
                # Convert rotation vector to angles
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                angles = cv2.RQDecomp3x3(rotation_matrix)[0]
                
                return {
                    'pitch': angles[0],
                    'yaw': angles[1],
                    'roll': angles[2],
                    'translation': translation_vector.flatten()
                }
        except:
            pass
        
        return None
    
    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> Optional[Dict]:
        """Process a single frame and extract eye tracking data"""
        try:
            # Validate input frame
            if frame is None or frame.size == 0:
                return None
            
            # Resize frame for better performance if too large
            height, width = frame.shape[:2]
            if width > 1280:
                scale_factor = 1280 / width
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                frame = cv2.resize(frame, (new_width, new_height))
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            if not results.multi_face_landmarks:
                return {
                    'blink': False,
                    'ear': 0.0,
                    'left_iris': None,
                    'right_iris': None,
                    'gaze_point': None,
                    'fixation': None,
                    'saccade_velocity': 0.0,
                    'head_pose': None,
                    'timestamp': timestamp if timestamp is not None else cv2.getTickCount() / cv2.getTickFrequency(),
                    'face_detected': False
                }
            
            # Get first face
            face_landmarks = results.multi_face_landmarks[0]
            frame_shape = frame.shape
            
            # Extract eye landmarks with error handling
            try:
                left_eye_points = self.extract_eye_landmarks(face_landmarks, self.LEFT_EYE_INDICES, frame_shape)
                right_eye_points = self.extract_eye_landmarks(face_landmarks, self.RIGHT_EYE_INDICES, frame_shape)
                
                # Extract specific points for EAR calculation
                left_ear_points = self.extract_eye_landmarks(face_landmarks, self.LEFT_EYE_EAR_INDICES, frame_shape)
                right_ear_points = self.extract_eye_landmarks(face_landmarks, self.RIGHT_EYE_EAR_INDICES, frame_shape)
                
            except Exception as e:
                print(f"Error extracting eye landmarks: {e}")
                left_eye_points = right_eye_points = []
                left_ear_points = right_ear_points = []
            
            # Calculate EAR for blink detection using specific EAR points
            left_ear = self.get_eye_aspect_ratio(left_ear_points) if len(left_ear_points) >= 6 else 0
            right_ear = self.get_eye_aspect_ratio(right_ear_points) if len(right_ear_points) >= 6 else 0
            avg_ear = (left_ear + right_ear) / 2.0 if left_ear > 0 and right_ear > 0 else max(left_ear, right_ear)
            
            # Update EAR history for adaptive threshold
            if avg_ear > 0:
                self.ear_history.append(avg_ear)
                if len(self.ear_history) > self.ear_history_size:
                    self.ear_history.pop(0)
            
            # Adaptive blink detection with duration filtering
            is_blink = self._detect_blink_with_duration_filter(avg_ear)
            
            # Get iris centers with error handling
            try:
                left_iris = self.get_iris_center(face_landmarks, self.LEFT_IRIS_INDICES, frame_shape)
                right_iris = self.get_iris_center(face_landmarks, self.RIGHT_IRIS_INDICES, frame_shape)
            except Exception as e:
                print(f"Error extracting iris centers: {e}")
                left_iris = right_iris = None
            
            # Calculate gaze point
            gaze_point = self.calculate_gaze_point(left_iris, right_iris)
            
            # Get current timestamp
            current_time = timestamp if timestamp is not None else cv2.getTickCount() / cv2.getTickFrequency()
            
            # Analyze fixations and saccades
            fixation = None
            saccade_velocity = 0
            fixation_detected = False
            
            if gaze_point:
                try:
                    fixation = self.detect_fixation(gaze_point, current_time)
                    if fixation:
                        fixation_detected = True
                        print(f"DEBUG: Fixation detected! Duration: {fixation['duration']:.3f}s, Center: {fixation['center']}")
                    saccade_velocity = self.calculate_saccade_velocity(gaze_point, current_time)
                except Exception as e:
                    print(f"Error in fixation/saccade analysis: {e}")
            else:
                # Even without gaze point, try to detect fixation from previous data
                # This helps when iris detection occasionally fails
                if hasattr(self, 'prev_gaze_point') and self.prev_gaze_point:
                    try:
                        # Use previous gaze point as fallback
                        fixation = self.detect_fixation(self.prev_gaze_point, current_time)
                        if fixation:
                            fixation_detected = True
                            print(f"DEBUG: Fallback fixation detected! Duration: {fixation['duration']:.3f}s")
                    except Exception as e:
                        print(f"Error in fallback fixation analysis: {e}")
            
            # Get head pose with error handling
            head_pose = None
            try:
                head_pose = self.get_head_pose(face_landmarks, frame_shape)
            except Exception as e:
                print(f"Error calculating head pose: {e}")
            
            # Draw landmarks on frame (optional, for debugging)
            try:
                self.draw_landmarks(frame, face_landmarks, left_iris, right_iris, gaze_point)
            except Exception as e:
                print(f"Error drawing landmarks: {e}")
            
            return {
                'blink': is_blink,
                'ear': avg_ear,
                'left_iris': left_iris,
                'right_iris': right_iris,
                'gaze_point': gaze_point,
                'fixation': fixation,
                'saccade_velocity': saccade_velocity,
                'head_pose': head_pose,
                'timestamp': current_time,
                'face_detected': True,
                'debug_info': {
                    'left_ear': left_ear,
                    'right_ear': right_ear,
                    'avg_ear': avg_ear,
                    'blink_threshold': self.blink_threshold,
                    'adaptive_threshold': self._get_current_adaptive_threshold(),
                    'ear_history_size': len(self.ear_history),
                    'ear_history_recent': self.ear_history[-3:] if len(self.ear_history) >= 3 else self.ear_history,
                    'blink_frames_count': len(self.blink_frames),
                    'frames_since_last_blink': self.frames_since_last_blink,
                    'left_eye_points_count': len(left_eye_points),
                    'right_eye_points_count': len(right_eye_points),
                    'left_ear_points_count': len(left_ear_points) if 'left_ear_points' in locals() else 0,
                    'right_ear_points_count': len(right_ear_points) if 'right_ear_points' in locals() else 0,
                    'gaze_point_valid': gaze_point is not None,
                    'fixation_detected': fixation_detected,
                    'current_fixation_active': self.current_fixation_start is not None,
                    'prev_gaze_point_exists': self.prev_gaze_point is not None,
                    'fixation_start_time': self.current_fixation_start,
                    'fixation_point': self.current_fixation_point
                }
            }
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return {
                'blink': False,
                'ear': 0.0,
                'left_iris': None,
                'right_iris': None,
                'gaze_point': None,
                'fixation': None,
                'saccade_velocity': 0.0,
                'head_pose': None,
                'timestamp': timestamp if timestamp is not None else cv2.getTickCount() / cv2.getTickFrequency(),
                'face_detected': False,
                'error': str(e)
            }
    
    def draw_landmarks(self, frame: np.ndarray, face_landmarks, 
                      left_iris: Optional[Tuple[float, float]], 
                      right_iris: Optional[Tuple[float, float]],
                      gaze_point: Optional[Tuple[float, float]]):
        """Draw eye tracking landmarks on frame"""
        # Draw face mesh (minimal)
        self.mp_drawing.draw_landmarks(
            frame, face_landmarks,
            self.mp_face_mesh.FACEMESH_CONTOURS,
            None,
            self.mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        
        # Draw iris centers
        if left_iris:
            cv2.circle(frame, (int(left_iris[0]), int(left_iris[1])), 3, (0, 255, 0), -1)
        if right_iris:
            cv2.circle(frame, (int(right_iris[0]), int(right_iris[1])), 3, (0, 255, 0), -1)
        
        # Draw gaze point
        if gaze_point:
            cv2.circle(frame, (int(gaze_point[0]), int(gaze_point[1])), 5, (255, 0, 0), -1)
            cv2.putText(frame, "Gaze", (int(gaze_point[0]) + 10, int(gaze_point[1])), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)