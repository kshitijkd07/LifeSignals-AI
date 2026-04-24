"""
AI Report Generator for Neurological Assessment
Generates comprehensive health insights and recommendations
"""

import numpy as np
from datetime import datetime
from typing import Dict, List, Any
import io
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

class AIReportGenerator:
    def __init__(self):
        self.condition_descriptions = {
            'Healthy': 'Normal oculomotor function with no significant abnormalities detected.',
            'Parkinson-like': 'Patterns consistent with Parkinsonian oculomotor characteristics including reduced blink rate and slower eye movements.',
            'ADHD-like': 'Patterns suggesting attention-related difficulties with increased eye movement variability and reduced fixation stability.',
            'Alzheimer-like': 'Patterns indicating potential cognitive processing changes with prolonged fixations and reduced oculomotor control.'
        }
        
        self.risk_level_descriptions = {
            'Low': 'Assessment indicates minimal deviation from normal oculomotor patterns.',
            'Moderate': 'Some oculomotor patterns warrant monitoring and potential follow-up assessment.',
            'High': 'Significant deviations detected that may benefit from professional neurological evaluation.'
        }
    
    def generate_report(self, features: np.ndarray, risk_score: float, 
                       risk_level: str, condition_probabilities: Dict[str, float]) -> Dict[str, Any]:
        """Generate comprehensive AI report"""
        
        # Get biomarker analysis
        from engine.inference import InferenceEngine
        inference_engine = InferenceEngine()
        biomarker_analysis = inference_engine.get_biomarker_analysis(features)
        
        # Generate report sections
        report_data = {
            'timestamp': datetime.now(),
            'risk_assessment': self._generate_risk_assessment(risk_score, risk_level),
            'condition_analysis': self._generate_condition_analysis(condition_probabilities),
            'biomarker_summary': self._generate_biomarker_summary(biomarker_analysis),
            'clinical_insights': self._generate_clinical_insights(biomarker_analysis, risk_level),
            'recommendations': self._generate_recommendations(risk_level, condition_probabilities),
            'limitations': self._generate_limitations_disclaimer(),
            'raw_data': {
                'features': features,
                'risk_score': risk_score,
                'risk_level': risk_level,
                'condition_probabilities': condition_probabilities,
                'biomarker_analysis': biomarker_analysis
            }
        }
        
        return report_data
    
    def _generate_risk_assessment(self, risk_score: float, risk_level: str) -> Dict[str, Any]:
        """Generate risk assessment section"""
        
        # Risk interpretation
        if risk_score < 30:
            interpretation = "Your oculomotor patterns appear largely within normal ranges. This suggests healthy eye movement control and attention mechanisms."
        elif risk_score < 70:
            interpretation = "Some oculomotor patterns show mild deviations from typical ranges. While not necessarily concerning, these patterns may warrant monitoring over time."
        else:
            interpretation = "Several oculomotor patterns show notable deviations from typical ranges. Consider discussing these findings with a healthcare professional for further evaluation."
        
        return {
            'score': risk_score,
            'level': risk_level,
            'interpretation': interpretation,
            'description': self.risk_level_descriptions[risk_level]
        }
    
    def _generate_condition_analysis(self, condition_probabilities: Dict[str, float]) -> Dict[str, Any]:
        """Generate condition-specific analysis"""
        
        # Sort conditions by probability
        sorted_conditions = sorted(condition_probabilities.items(), key=lambda x: x[1], reverse=True)
        primary_condition = sorted_conditions[0]
        
        analysis = {
            'primary_pattern': primary_condition[0],
            'primary_probability': primary_condition[1],
            'all_probabilities': condition_probabilities,
            'interpretation': self._interpret_condition_pattern(primary_condition[0], primary_condition[1])
        }
        
        return analysis
    
    def _interpret_condition_pattern(self, condition: str, probability: float) -> str:
        """Interpret condition pattern probability"""
        
        base_description = self.condition_descriptions[condition]
        
        if probability > 60:
            confidence = "Strong patterns suggest"
        elif probability > 40:
            confidence = "Moderate patterns indicate"
        else:
            confidence = "Mild patterns may suggest"
        
        return f"{confidence} {base_description.lower()}"
    
    def _generate_biomarker_summary(self, biomarker_analysis: Dict[str, Dict]) -> Dict[str, Any]:
        """Generate biomarker summary"""
        
        normal_count = sum(1 for b in biomarker_analysis.values() if b['status'] == 'Normal')
        total_count = len(biomarker_analysis)
        
        # Identify key deviations
        significant_deviations = []
        for name, data in biomarker_analysis.items():
            if data['status'] != 'Normal' and data['deviation'] > 0.3:
                significant_deviations.append({
                    'biomarker': name,
                    'status': data['status'],
                    'value': data['value'],
                    'interpretation': data['interpretation']
                })
        
        summary = {
            'normal_biomarkers': normal_count,
            'total_biomarkers': total_count,
            'normal_percentage': (normal_count / total_count) * 100 if total_count > 0 else 0,
            'significant_deviations': significant_deviations,
            'overall_assessment': self._assess_overall_biomarker_health(normal_count, total_count)
        }
        
        return summary
    
    def _assess_overall_biomarker_health(self, normal_count: int, total_count: int) -> str:
        """Assess overall biomarker health"""
        if total_count == 0:
            return "Insufficient data for assessment."
        
        percentage = (normal_count / total_count) * 100
        
        if percentage >= 80:
            return "Excellent oculomotor biomarker profile with most metrics in healthy ranges."
        elif percentage >= 60:
            return "Good oculomotor profile with some areas for potential improvement."
        elif percentage >= 40:
            return "Mixed oculomotor profile with several metrics outside normal ranges."
        else:
            return "Multiple oculomotor metrics show deviations that may warrant professional evaluation."
    
    def _generate_clinical_insights(self, biomarker_analysis: Dict[str, Dict], risk_level: str) -> List[str]:
        """Generate clinical insights based on biomarker patterns"""
        
        insights = []
        
        # Analyze blink patterns
        if 'blink_rate' in biomarker_analysis:
            blink_data = biomarker_analysis['blink_rate']
            if blink_data['status'] == 'Below Normal':
                insights.append("Reduced blink rate observed, which may indicate focused attention states or potential oculomotor control variations.")
            elif blink_data['status'] == 'Above Normal':
                insights.append("Elevated blink rate detected, possibly related to eye strain, anxiety, or attention-related factors.")
        
        # Analyze fixation patterns
        if 'fixation_stability' in biomarker_analysis:
            fixation_data = biomarker_analysis['fixation_stability']
            if fixation_data['status'] == 'Below Normal':
                insights.append("Reduced fixation stability may indicate challenges with sustained visual attention or oculomotor control.")
        
        # Analyze attention patterns
        if 'attention_variance' in biomarker_analysis:
            attention_data = biomarker_analysis['attention_variance']
            if attention_data['status'] == 'Above Normal':
                insights.append("Increased attention variance suggests potential difficulties with sustained focus and visual attention control.")
        
        # Risk-based insights
        if risk_level == 'High':
            insights.append("Multiple oculomotor patterns show significant deviations, suggesting the value of professional neurological assessment.")
        elif risk_level == 'Moderate':
            insights.append("Some oculomotor patterns warrant monitoring; consider periodic reassessment to track changes over time.")
        
        if not insights:
            insights.append("Oculomotor patterns appear largely within expected ranges for healthy individuals.")
        
        return insights
    
    def _generate_recommendations(self, risk_level: str, condition_probabilities: Dict[str, float]) -> List[str]:
        """Generate personalized recommendations"""
        
        recommendations = []
        
        # Risk-based recommendations
        if risk_level == 'High':
            recommendations.extend([
                "Consider consultation with a neurologist or ophthalmologist for comprehensive evaluation",
                "Schedule regular monitoring assessments to track changes in oculomotor patterns",
                "Maintain a log of any vision-related symptoms or changes in daily activities"
            ])
        elif risk_level == 'Moderate':
            recommendations.extend([
                "Consider periodic reassessment to monitor oculomotor pattern changes",
                "Maintain good eye health practices including regular breaks from screen time",
                "Discuss findings with your primary healthcare provider during routine visits"
            ])
        else:
            recommendations.extend([
                "Continue maintaining healthy eye habits and regular vision care",
                "Consider annual reassessment for ongoing monitoring",
                "Practice good screen hygiene and take regular visual breaks"
            ])
        
        # Condition-specific recommendations
        primary_condition = max(condition_probabilities.items(), key=lambda x: x[1])[0]
        
        if primary_condition == 'ADHD-like' and condition_probabilities[primary_condition] > 40:
            recommendations.append("Consider strategies to improve sustained attention and reduce visual distractions in work/study environments")
        
        if primary_condition == 'Parkinson-like' and condition_probabilities[primary_condition] > 40:
            recommendations.append("Consider discussing movement-related symptoms with a healthcare provider if not already evaluated")
        
        # General wellness recommendations
        recommendations.extend([
            "Maintain regular sleep schedule as sleep affects oculomotor function",
            "Stay hydrated and maintain balanced nutrition for optimal neurological health",
            "Engage in regular physical exercise which supports overall neurological wellness"
        ])
        
        return recommendations
    
    def _generate_limitations_disclaimer(self) -> str:
        """Generate limitations and ethical disclaimer"""
        
        disclaimer = """
        IMPORTANT LIMITATIONS AND DISCLAIMERS:
        
        • This assessment is a screening tool only and does not constitute medical diagnosis
        • Results are based on oculomotor patterns and should not replace professional medical evaluation
        • Individual variations in eye movement patterns are normal and may not indicate pathology
        • Environmental factors, fatigue, medications, and other conditions may affect results
        • This tool is designed for monitoring and awareness purposes, not diagnostic decision-making
        • Always consult qualified healthcare professionals for medical concerns or symptoms
        • Results should be interpreted in conjunction with clinical history and examination
        • This system has not been validated for clinical diagnostic use
        
        For medical concerns, please consult with appropriate healthcare professionals including 
        neurologists, ophthalmologists, or your primary care physician.
        """
        
        return disclaimer.strip()
    
    def generate_pdf_report(self, report_data: Dict[str, Any]) -> bytes:
        """Generate PDF report from report data"""
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            alignment=1  # Center alignment
        )
        story.append(Paragraph("NeuroLens Assessment Report", title_style))
        story.append(Spacer(1, 20))
        
        # Assessment Date
        date_str = report_data['timestamp'].strftime("%B %d, %Y at %I:%M %p")
        story.append(Paragraph(f"<b>Assessment Date:</b> {date_str}", styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Risk Assessment
        story.append(Paragraph("Risk Assessment", styles['Heading2']))
        risk_data = report_data['risk_assessment']
        story.append(Paragraph(f"<b>Risk Score:</b> {risk_data['score']:.1f}/100", styles['Normal']))
        story.append(Paragraph(f"<b>Risk Level:</b> {risk_data['level']}", styles['Normal']))
        story.append(Paragraph(f"<b>Interpretation:</b> {risk_data['interpretation']}", styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Condition Analysis
        story.append(Paragraph("Pattern Analysis", styles['Heading2']))
        condition_data = report_data['condition_analysis']
        story.append(Paragraph(f"<b>Primary Pattern:</b> {condition_data['primary_pattern']}", styles['Normal']))
        story.append(Paragraph(f"<b>Confidence:</b> {condition_data['primary_probability']:.1f}%", styles['Normal']))
        story.append(Paragraph(f"<b>Analysis:</b> {condition_data['interpretation']}", styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Biomarker Summary
        story.append(Paragraph("Biomarker Summary", styles['Heading2']))
        biomarker_data = report_data['biomarker_summary']
        story.append(Paragraph(f"<b>Normal Biomarkers:</b> {biomarker_data['normal_biomarkers']}/{biomarker_data['total_biomarkers']} ({biomarker_data['normal_percentage']:.1f}%)", styles['Normal']))
        story.append(Paragraph(f"<b>Overall Assessment:</b> {biomarker_data['overall_assessment']}", styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Clinical Insights
        story.append(Paragraph("Clinical Insights", styles['Heading2']))
        for insight in report_data['clinical_insights']:
            story.append(Paragraph(f"• {insight}", styles['Normal']))
        story.append(Spacer(1, 15))
        
        # Recommendations
        story.append(Paragraph("Recommendations", styles['Heading2']))
        for recommendation in report_data['recommendations']:
            story.append(Paragraph(f"• {recommendation}", styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Disclaimer
        story.append(Paragraph("Important Disclaimers", styles['Heading2']))
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.grey
        )
        story.append(Paragraph(report_data['limitations'], disclaimer_style))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.getvalue()
    
    def format_report_for_display(self, report_data: Dict[str, Any]) -> str:
        """Format report for text display"""
        
        output = []
        output.append("=" * 60)
        output.append("NEUROLENS ASSESSMENT REPORT")
        output.append("=" * 60)
        output.append("")
        
        # Assessment info
        date_str = report_data['timestamp'].strftime("%B %d, %Y at %I:%M %p")
        output.append(f"Assessment Date: {date_str}")
        output.append("")
        
        # Risk assessment
        risk_data = report_data['risk_assessment']
        output.append("RISK ASSESSMENT")
        output.append("-" * 20)
        output.append(f"Risk Score: {risk_data['score']:.1f}/100")
        output.append(f"Risk Level: {risk_data['level']}")
        output.append(f"Interpretation: {risk_data['interpretation']}")
        output.append("")
        
        # Condition analysis
        condition_data = report_data['condition_analysis']
        output.append("PATTERN ANALYSIS")
        output.append("-" * 20)
        output.append(f"Primary Pattern: {condition_data['primary_pattern']}")
        output.append(f"Confidence: {condition_data['primary_probability']:.1f}%")
        output.append(f"Analysis: {condition_data['interpretation']}")
        output.append("")
        
        # Clinical insights
        output.append("CLINICAL INSIGHTS")
        output.append("-" * 20)
        for insight in report_data['clinical_insights']:
            output.append(f"• {insight}")
        output.append("")
        
        # Recommendations
        output.append("RECOMMENDATIONS")
        output.append("-" * 20)
        for recommendation in report_data['recommendations']:
            output.append(f"• {recommendation}")
        output.append("")
        
        return "\n".join(output)