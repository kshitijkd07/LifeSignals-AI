"""
Interactive Assessment Guidance System
Provides real-time visual cues and instructions for optimal assessment accuracy
"""

import streamlit as st
import numpy as np
import time
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px

class AssessmentGuidance:
    """Interactive guidance system for optimal assessment results"""
    
    def __init__(self):
        self.guidance_phases = [
            {
                'name': 'Setup Phase',
                'duration': 10,
                'instructions': [
                    "Position yourself 50-70cm from the screen",
                    "Ensure your face is well-lit and clearly visible",
                    "Remove glasses if possible for better eye tracking",
                    "Sit comfortably with your head relatively still"
                ],
                'visual_cues': ['distance_indicator', 'lighting_check', 'face_detection']
            },
            {
                'name': 'Natural Viewing',
                'duration': 20,
                'instructions': [
                    "Look naturally at the screen",
                    "Let your eyes move freely - don't force anything",
                    "Blink normally - don't try to control blinking",
                    "Stay relaxed and comfortable"
                ],
                'visual_cues': ['natural_movement', 'blink_indicator']
            },
            {
                'name': 'Gentle Scanning',
                'duration': 15,
                'instructions': [
                    "Slowly look around different parts of the screen",
                    "Focus briefly on different areas",
                    "Move your eyes smoothly, not quickly",
                    "Continue blinking naturally"
                ],
                'visual_cues': ['scanning_targets', 'smooth_movement']
            },
            {
                'name': 'Central Focus',
                'duration': 10,
                'instructions': [
                    "Look at the center of the screen",
                    "Try to maintain steady focus",
                    "Small eye movements are normal",
                    "Keep breathing normally"
                ],
                'visual_cues': ['center_target', 'stability_indicator']
            },
            {
                'name': 'Final Phase',
                'duration': 5,
                'instructions': [
                    "Continue looking naturally",
                    "Assessment almost complete",
                    "Maintain comfortable position",
                    "Stay relaxed"
                ],
                'visual_cues': ['completion_indicator']
            }
        ]
        
        self.quality_indicators = {