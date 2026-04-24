"""
Interactive Dashboard for NeuroLens Results
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, Any, List

class Dashboard:
    def __init__(self):
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e', 
            'success': '#2ca02c',
            'warning': '#ff9800',
            'danger': '#d62728',
            'info': '#17a2b8'
        }
    
    def render_results(self, features: np.ndarray, risk_score: float, 
                      risk_level: str, report_data: Dict[str, Any]):
        """Render complete results dashboard"""
        
        # Header with key metrics
        self._render_header_metrics(risk_score, risk_level, report_data)
        
        # Main content in columns
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Risk visualization
            self._render_risk_gauge(risk_score, risk_level)
            
            # Biomarker analysis
            self._render_biomarker_analysis(report_data['raw_data']['biomarker_analysis'])
            
        with col2:
            # Condition probabilities
            self._render_condition_probabilities(report_data['raw_data']['condition_probabilities'])
            
            # Key insights
            self._render_key_insights(report_data['clinical_insights'])
        
        # Detailed sections
        st.markdown("---")
        
        # Biomarker details
        self._render_biomarker_details(report_data['raw_data']['biomarker_analysis'])
        
        # Recommendations
        self._render_recommendations(report_data['recommendations'])
        
        # Report summary
        self._render_report_summary(report_data)
    
    def _render_header_metrics(self, risk_score: float, risk_level: str, report_data: Dict[str, Any]):
        """Render header with key metrics"""
        
        biomarker_data = report_data['biomarker_summary']
        condition_data = report_data['condition_analysis']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # Risk score with color coding
            color = self._get_risk_color(risk_level)
            st.metric(
                label="🎯 Risk Score",
                value=f"{risk_score:.1f}/100",
                delta=f"{risk_level} Risk"
            )
        
        with col2:
            st.metric(
                label="🧠 Primary Pattern",
                value=condition_data['primary_pattern'],
                delta=f"{condition_data['primary_probability']:.1f}% confidence"
            )
        
        with col3:
            st.metric(
                label="✅ Normal Biomarkers",
                value=f"{biomarker_data['normal_biomarkers']}/{biomarker_data['total_biomarkers']}",
                delta=f"{biomarker_data['normal_percentage']:.1f}%"
            )
        
        with col4:
            assessment_time = report_data['timestamp'].strftime("%H:%M")
            st.metric(
                label="⏰ Assessment Time",
                value=assessment_time,
                delta="60 seconds"
            )
    
    def _render_risk_gauge(self, risk_score: float, risk_level: str):
        """Render risk score gauge chart"""
        
        st.markdown("### 🎯 Neurological Risk Assessment")
        
        # Create gauge chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = risk_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Risk Score"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': self._get_risk_color(risk_level)},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk level description
        risk_descriptions = {
            'Low': '🟢 **Low Risk**: Oculomotor patterns appear largely normal',
            'Moderate': '🟡 **Moderate Risk**: Some patterns warrant monitoring',
            'High': '🔴 **High Risk**: Multiple deviations detected, consider professional evaluation'
        }
        
        st.markdown(risk_descriptions.get(risk_level, ''))
    
    def _render_condition_probabilities(self, condition_probabilities: Dict[str, float]):
        """Render condition probability chart"""
        
        st.markdown("### 🧠 Pattern Analysis")
        
        # Prepare data
        conditions = list(condition_probabilities.keys())
        probabilities = list(condition_probabilities.values())
        
        # Create bar chart
        fig = px.bar(
            x=probabilities,
            y=conditions,
            orientation='h',
            title="Neurological Pattern Probabilities",
            labels={'x': 'Probability (%)', 'y': 'Pattern Type'},
            color=probabilities,
            color_continuous_scale='RdYlBu_r'
        )
        
        fig.update_layout(
            height=300,
            showlegend=False,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Show top pattern
        top_condition = max(condition_probabilities.items(), key=lambda x: x[1])
        st.info(f"**Primary Pattern**: {top_condition[0]} ({top_condition[1]:.1f}% confidence)")
    
    def _render_biomarker_analysis(self, biomarker_analysis: Dict[str, Dict]):
        """Render biomarker analysis chart"""
        
        st.markdown("### 📊 Biomarker Analysis")
        
        # Prepare data for visualization
        biomarker_names = []
        values = []
        statuses = []
        deviations = []
        
        for name, data in biomarker_analysis.items():
            biomarker_names.append(name.replace('_', ' ').title())
            values.append(data['value'])
            statuses.append(data['status'])
            deviations.append(data['deviation'])
        
        # Create DataFrame
        df = pd.DataFrame({
            'Biomarker': biomarker_names,
            'Value': values,
            'Status': statuses,
            'Deviation': deviations
        })
        
        # Create scatter plot
        color_map = {'Normal': 'green', 'Below Normal': 'orange', 'Above Normal': 'red'}
        fig = px.scatter(
            df, 
            x='Biomarker', 
            y='Deviation',
            color='Status',
            size='Deviation',
            title="Biomarker Deviation Analysis",
            color_discrete_map=color_map,
            hover_data=['Value']
        )
        
        fig.update_layout(
            height=400,
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_key_insights(self, insights: List[str]):
        """Render key clinical insights"""
        
        st.markdown("### 💡 Key Insights")
        
        for i, insight in enumerate(insights[:3], 1):  # Show top 3 insights
            st.markdown(f"**{i}.** {insight}")
        
        if len(insights) > 3:
            with st.expander("View More Insights"):
                for i, insight in enumerate(insights[3:], 4):
                    st.markdown(f"**{i}.** {insight}")
    
    def _render_biomarker_details(self, biomarker_analysis: Dict[str, Dict]):
        """Render detailed biomarker information"""
        
        st.markdown("### 🔬 Detailed Biomarker Analysis")
        
        # Create tabs for different biomarker categories
        tab1, tab2, tab3 = st.tabs(["Eye Movement", "Attention", "Motor Control"])
        
        with tab1:
            self._render_biomarker_category(biomarker_analysis, [
                'saccade_velocity_mean', 'saccade_velocity_std', 'microsaccade_rate'
            ], "Eye Movement Metrics")
        
        with tab2:
            self._render_biomarker_category(biomarker_analysis, [
                'avg_fixation_duration', 'fixation_stability', 'attention_variance'
            ], "Attention Metrics")
        
        with tab3:
            self._render_biomarker_category(biomarker_analysis, [
                'blink_rate', 'gaze_drift_variance'
            ], "Motor Control Metrics")
    
    def _render_biomarker_category(self, biomarker_analysis: Dict[str, Dict], 
                                  biomarker_names: List[str], category_title: str):
        """Render biomarkers for a specific category"""
        
        for biomarker_name in biomarker_names:
            if biomarker_name in biomarker_analysis:
                data = biomarker_analysis[biomarker_name]
                
                # Create columns for biomarker display
                col1, col2, col3 = st.columns([2, 1, 2])
                
                with col1:
                    display_name = biomarker_name.replace('_', ' ').title()
                    st.markdown(f"**{display_name}**")
                    st.markdown(f"Value: {data['value']:.2f}")
                    
                    if 'normal_range' in data and data['normal_range']:
                        unit = data['normal_range'].get('unit', '')
                        st.markdown(f"Unit: {unit}")
                
                with col2:
                    # Status indicator
                    status_color = {
                        'Normal': '🟢',
                        'Below Normal': '🟡', 
                        'Above Normal': '🔴'
                    }
                    st.markdown(f"{status_color.get(data['status'], '⚪')} {data['status']}")
                
                with col3:
                    st.markdown(f"*{data['interpretation']}*")
                
                st.markdown("---")
    
    def _render_recommendations(self, recommendations: List[str]):
        """Render personalized recommendations"""
        
        st.markdown("### 📋 Personalized Recommendations")
        
        # Categorize recommendations
        immediate_actions = []
        monitoring_actions = []
        lifestyle_actions = []
        
        for rec in recommendations:
            if any(word in rec.lower() for word in ['consult', 'doctor', 'professional', 'neurologist']):
                immediate_actions.append(rec)
            elif any(word in rec.lower() for word in ['monitor', 'track', 'reassess', 'periodic']):
                monitoring_actions.append(rec)
            else:
                lifestyle_actions.append(rec)
        
        # Display categorized recommendations
        if immediate_actions:
            st.markdown("#### 🚨 Immediate Actions")
            for rec in immediate_actions:
                st.markdown(f"• {rec}")
        
        if monitoring_actions:
            st.markdown("#### 📊 Monitoring & Follow-up")
            for rec in monitoring_actions:
                st.markdown(f"• {rec}")
        
        if lifestyle_actions:
            st.markdown("#### 🌟 Lifestyle & Wellness")
            for rec in lifestyle_actions:
                st.markdown(f"• {rec}")
    
    def _render_report_summary(self, report_data: Dict[str, Any]):
        """Render report summary and disclaimer"""
        
        st.markdown("### 📄 Assessment Summary")
        
        # Summary statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Assessment Overview")
            st.markdown(f"**Date**: {report_data['timestamp'].strftime('%B %d, %Y')}")
            st.markdown(f"**Duration**: 60 seconds")
            st.markdown(f"**Biomarkers Analyzed**: {report_data['biomarker_summary']['total_biomarkers']}")
            st.markdown(f"**Risk Level**: {report_data['risk_assessment']['level']}")
        
        with col2:
            st.markdown("#### Key Findings")
            st.markdown(f"**Primary Pattern**: {report_data['condition_analysis']['primary_pattern']}")
            st.markdown(f"**Normal Biomarkers**: {report_data['biomarker_summary']['normal_percentage']:.1f}%")
            st.markdown(f"**Clinical Insights**: {len(report_data['clinical_insights'])} identified")
            st.markdown(f"**Recommendations**: {len(report_data['recommendations'])} provided")
        
        # Important disclaimer
        st.warning("""
        **⚠️ Important Disclaimer**: This assessment is a screening tool only and does not constitute 
        medical diagnosis. Results should not replace professional medical evaluation. Always consult 
        qualified healthcare professionals for medical concerns or symptoms.
        """)
    
    def _get_risk_color(self, risk_level: str) -> str:
        """Get color based on risk level"""
        color_map = {
            'Low': self.colors['success'],
            'Moderate': self.colors['warning'],
            'High': self.colors['danger']
        }
        return color_map.get(risk_level, self.colors['info'])
    
    def render_live_metrics(self, current_metrics: Dict[str, float]):
        """Render live metrics during assessment"""
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            blink_rate = current_metrics.get('blink_rate', 0)
            st.metric("👁️ Blink Rate", f"{blink_rate:.1f}/min")
        
        with col2:
            stability = current_metrics.get('gaze_stability', 0)
            st.metric("🎯 Gaze Stability", f"{stability:.2f}")
        
        with col3:
            attention = current_metrics.get('attention_score', 0)
            st.metric("🧠 Attention Score", f"{attention:.2f}")
    
    def render_assessment_progress(self, elapsed_time: float, total_time: float = 60.0):
        """Render assessment progress"""
        
        progress = min(elapsed_time / total_time, 1.0)
        
        # Progress bar
        st.progress(progress)
        
        # Time display
        remaining = max(0, total_time - elapsed_time)
        st.markdown(f"**Time Remaining**: {remaining:.1f} seconds")
        
        # Instructions based on progress
        if progress < 0.2:
            st.info("🎯 Look naturally at the screen. The assessment is beginning...")
        elif progress < 0.5:
            st.info("👀 Continue looking at the screen normally. We're tracking your eye movements.")
        elif progress < 0.8:
            st.info("⏰ Almost done! Keep looking at the screen naturally.")
        else:
            st.success("✅ Assessment nearly complete! Processing your results...")
    
    def render_enhanced_results(self, clinical_assessment: Any, assessment_quality: Any, report_data: Dict[str, Any]):
        """Render enhanced clinical-grade results dashboard"""
        
        # Enhanced header with quality indicators
        self._render_enhanced_header(clinical_assessment, assessment_quality)
        
        # Quality assurance section
        if not assessment_quality.clinical_validity:
            st.error("⚠️ **Assessment Quality Warning**")
            st.warning("This assessment does not meet clinical standards. Results should be interpreted with caution.")
            
            with st.expander("Quality Issues", expanded=True):
                for rec in assessment_quality.recommendations:
                    st.write(f"• {rec}")
        
        # Main dashboard layout
        col1, col2 = st.columns([3, 2])
        
        with col1:
            # Enhanced risk visualization with confidence
            self._render_enhanced_risk_gauge(clinical_assessment)
            
            # Comprehensive biomarker analysis
            self._render_enhanced_biomarker_analysis(clinical_assessment.biomarker_analysis)
            
        with col2:
            # Enhanced condition assessment
            self._render_enhanced_condition_analysis(clinical_assessment.condition_probabilities)
            
            # Quality metrics
            self._render_quality_metrics(clinical_assessment.quality_metrics, assessment_quality)
        
        # Clinical interpretation section
        st.markdown("---")
        st.markdown("## 🩺 Clinical Interpretation")
        
        # Confidence indicator
        confidence_color = "green" if clinical_assessment.confidence > 0.8 else "orange" if clinical_assessment.confidence > 0.6 else "red"
        st.markdown(f"**Assessment Confidence:** :{confidence_color}[{clinical_assessment.confidence:.1%}]")
        
        # Clinical interpretation
        st.info(clinical_assessment.clinical_interpretation)
        
        # Recommendations
        if clinical_assessment.recommendations:
            st.markdown("### 📋 Clinical Recommendations")
            for i, rec in enumerate(clinical_assessment.recommendations, 1):
                st.write(f"{i}. {rec}")
        
        # Detailed biomarker breakdown
        self._render_detailed_biomarker_breakdown(clinical_assessment.biomarker_analysis)
        
        # Technical details (expandable)
        with st.expander("🔬 Technical Details", expanded=False):
            self._render_technical_details(clinical_assessment, assessment_quality)
    
    def _render_enhanced_header(self, clinical_assessment: Any, assessment_quality: Any):
        """Render enhanced header with quality indicators"""
        st.markdown("# 🧠 NeuroLens Clinical Assessment Results")
        
        # Quality badge
        if assessment_quality.clinical_validity and clinical_assessment.confidence > 0.8:
            st.success("✅ **Clinical-Grade Assessment** - High confidence results")
        elif assessment_quality.clinical_validity:
            st.info("ℹ️ **Standard Assessment** - Reliable results")
        else:
            st.warning("⚠️ **Limited Assessment** - Results require careful interpretation")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            risk_color = "red" if clinical_assessment.risk_score > 60 else "orange" if clinical_assessment.risk_score > 30 else "green"
            st.metric("Risk Level", clinical_assessment.risk_level, 
                     f"{clinical_assessment.risk_score:.0f}%", delta_color="inverse")
        
        with col2:
            confidence_color = "green" if clinical_assessment.confidence > 0.8 else "orange"
            st.metric("Confidence", f"{clinical_assessment.confidence:.1%}")
        
        with col3:
            quality_score = assessment_quality.overall_confidence
            quality_color = "green" if quality_score > 0.8 else "orange"
            st.metric("Data Quality", f"{quality_score:.1%}")
        
        with col4:
            validation_status = "✅ Valid" if clinical_assessment.validation_passed else "⚠️ Limited"
            st.metric("Clinical Validity", validation_status)
    
    def _render_enhanced_risk_gauge(self, clinical_assessment: Any):
        """Render enhanced risk gauge with confidence bands"""
        st.markdown("### 🎯 Risk Assessment")
        
        # Create enhanced gauge chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = clinical_assessment.risk_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"Risk Score (Confidence: {clinical_assessment.confidence:.1%})"},
            delta = {'reference': 25, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 25], 'color': "lightgreen"},
                    {'range': [25, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 75
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk interpretation
        if clinical_assessment.risk_score < 25:
            st.success("🟢 **Low Risk** - Oculomotor patterns appear healthy")
        elif clinical_assessment.risk_score < 60:
            st.warning("🟡 **Moderate Risk** - Some patterns warrant monitoring")
        else:
            st.error("🔴 **High Risk** - Patterns suggest further evaluation needed")
    
    def _render_enhanced_biomarker_analysis(self, biomarker_analysis: Dict[str, Any]):
        """Render comprehensive biomarker analysis"""
        st.markdown("### 🔬 Biomarker Analysis")
        
        if not biomarker_analysis:
            st.info("Biomarker analysis not available")
            return
        
        # Create biomarker status summary
        optimal_count = sum(1 for analysis in biomarker_analysis.values() 
                          if analysis.get('status') == 'Optimal')
        acceptable_count = sum(1 for analysis in biomarker_analysis.values() 
                             if analysis.get('status') == 'Acceptable')
        concerning_count = len(biomarker_analysis) - optimal_count - acceptable_count
        
        # Status overview
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🟢 Optimal", optimal_count)
        with col2:
            st.metric("🟡 Acceptable", acceptable_count)
        with col3:
            st.metric("🔴 Concerning", concerning_count)
        
        # Biomarker chart
        biomarker_names = list(biomarker_analysis.keys())
        biomarker_values = [analysis['value'] for analysis in biomarker_analysis.values()]
        biomarker_statuses = [analysis['status'] for analysis in biomarker_analysis.values()]
        
        # Color mapping
        status_colors = {'Optimal': 'green', 'Acceptable': 'orange', 'Below Normal': 'red', 'Above Normal': 'red'}
        colors = [status_colors.get(status, 'gray') for status in biomarker_statuses]
        
        fig = go.Figure(data=go.Bar(
            x=biomarker_names,
            y=biomarker_values,
            marker_color=colors,
            text=biomarker_statuses,
            textposition='auto'
        ))
        
        fig.update_layout(
            title="Biomarker Status Overview",
            xaxis_title="Biomarkers",
            yaxis_title="Values",
            height=400,
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def _render_enhanced_condition_analysis(self, condition_probabilities: Dict[str, float]):
        """Render enhanced condition probability analysis"""
        st.markdown("### 🧬 Condition Analysis")
        
        # Sort conditions by probability
        sorted_conditions = sorted(condition_probabilities.items(), key=lambda x: x[1], reverse=True)
        
        # Create pie chart
        labels = [cond.replace('_', ' ').title() for cond, _ in sorted_conditions]
        values = [prob for _, prob in sorted_conditions]
        
        fig = go.Figure(data=go.Pie(
            labels=labels,
            values=values,
            hole=0.3,
            textinfo='label+percent'
        ))
        
        fig.update_layout(
            title="Condition Probability Distribution",
            height=300
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Condition details
        for condition, probability in sorted_conditions:
            if probability > 10:  # Only show significant probabilities
                condition_name = condition.replace('_', ' ').title()
                if probability > 50:
                    st.success(f"**{condition_name}**: {probability:.1f}%")
                elif probability > 25:
                    st.warning(f"**{condition_name}**: {probability:.1f}%")
                else:
                    st.info(f"**{condition_name}**: {probability:.1f}%")
    
    def _render_quality_metrics(self, quality_metrics: Dict[str, float], assessment_quality: Any):
        """Render quality metrics dashboard"""
        st.markdown("### 📊 Assessment Quality")
        
        # Overall quality score
        overall_quality = quality_metrics.get('overall_quality', 0)
        quality_color = "green" if overall_quality > 0.8 else "orange" if overall_quality > 0.6 else "red"
        
        st.markdown(f"**Overall Quality:** :{quality_color}[{overall_quality:.1%}]")
        
        # Quality breakdown
        quality_items = [
            ("Feature Completeness", quality_metrics.get('feature_completeness', 0)),
            ("Feature Validity", quality_metrics.get('feature_validity', 0)),
            ("Data Confidence", quality_metrics.get('data_confidence', 0)),
            ("Clinical Validity", quality_metrics.get('clinical_validity', 0))
        ]
        
        for name, value in quality_items:
            progress_color = "green" if value > 0.8 else "orange" if value > 0.6 else "red"
            st.progress(value, text=f"{name}: {value:.1%}")
        
        # Technical quality details
        if hasattr(assessment_quality, 'technical_quality'):
            with st.expander("Technical Quality Details"):
                for metric, value in assessment_quality.technical_quality.items():
                    st.write(f"**{metric.replace('_', ' ').title()}:** {value:.1%}")
    
    def _render_detailed_biomarker_breakdown(self, biomarker_analysis: Dict[str, Any]):
        """Render detailed biomarker breakdown"""
        st.markdown("---")
        st.markdown("## 🔍 Detailed Biomarker Analysis")
        
        if not biomarker_analysis:
            st.info("Detailed biomarker analysis not available")
            return
        
        # Create tabs for different biomarker categories
        blink_markers = {k: v for k, v in biomarker_analysis.items() if 'blink' in k.lower()}
        fixation_markers = {k: v for k, v in biomarker_analysis.items() if 'fixation' in k.lower()}
        saccade_markers = {k: v for k, v in biomarker_analysis.items() if 'saccade' in k.lower()}
        other_markers = {k: v for k, v in biomarker_analysis.items() 
                        if not any(term in k.lower() for term in ['blink', 'fixation', 'saccade'])}
        
        tab1, tab2, tab3, tab4 = st.tabs(["👁️ Blink Analysis", "🎯 Fixation Analysis", "⚡ Saccade Analysis", "🧠 Other Metrics"])
        
        with tab1:
            self._render_biomarker_category(blink_markers, "Blink-related biomarkers measure eyelid movement patterns")
        
        with tab2:
            self._render_biomarker_category(fixation_markers, "Fixation biomarkers assess visual attention and stability")
        
        with tab3:
            self._render_biomarker_category(saccade_markers, "Saccade biomarkers evaluate rapid eye movement control")
        
        with tab4:
            self._render_biomarker_category(other_markers, "Additional oculomotor and coordination metrics")
    
    def _render_biomarker_category(self, biomarkers: Dict[str, Any], description: str):
        """Render a category of biomarkers"""
        if not biomarkers:
            st.info("No biomarkers in this category")
            return
        
        st.markdown(f"*{description}*")
        st.markdown("")
        
        for name, analysis in biomarkers.items():
            # Biomarker card
            with st.container():
                col1, col2, col3 = st.columns([2, 1, 2])
                
                with col1:
                    display_name = name.replace('_', ' ').title()
                    st.markdown(f"**{display_name}**")
                    st.write(f"Value: {analysis['value']} {analysis.get('unit', '')}")
                
                with col2:
                    status = analysis['status']
                    if status == 'Optimal':
                        st.success(status)
                    elif status == 'Acceptable':
                        st.warning(status)
                    else:
                        st.error(status)
                
                with col3:
                    if 'optimal_range' in analysis:
                        opt_range = analysis['optimal_range']
                        st.write(f"Optimal: {opt_range[0]}-{opt_range[1]} {analysis.get('unit', '')}")
                    
                    if 'deviation_percent' in analysis:
                        st.write(f"Deviation: {analysis['deviation_percent']}%")
                
                # Clinical significance
                if 'clinical_significance' in analysis:
                    st.caption(analysis['clinical_significance'])
                
                st.markdown("---")
    
    def _render_technical_details(self, clinical_assessment: Any, assessment_quality: Any):
        """Render technical details for advanced users"""
        
        # Assessment metadata
        st.markdown("### Assessment Metadata")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Clinical Assessment:**")
            st.json({
                'risk_score': clinical_assessment.risk_score,
                'risk_level': clinical_assessment.risk_level,
                'confidence': clinical_assessment.confidence,
                'validation_passed': clinical_assessment.validation_passed
            })
        
        with col2:
            st.write("**Quality Metrics:**")
            st.json(clinical_assessment.quality_metrics)
        
        # Condition probabilities
        st.markdown("### Condition Probabilities")
        st.json(clinical_assessment.condition_probabilities)
        
        # Quality assessment details
        if hasattr(assessment_quality, 'technical_quality'):
            st.markdown("### Technical Quality")
            st.json(assessment_quality.technical_quality)