"""
Simple Professional UI for testing
"""

import streamlit as st

class ProfessionalUI:
    """Simple professional UI for testing"""
    
    def __init__(self):
        self.colors = {'primary': '#2E86AB'}
        st.set_page_config(page_title="NeuroLens Professional", layout="wide")
    
    def render_professional_header(self, title, subtitle, status=None):
        st.markdown(f"# 🧠 {title}")
        st.markdown(f"*{subtitle}*")
        if status:
            st.success(f"Status: {status}")
    
    def render_professional_card(self, title, content, icon="📊"):
        with st.container():
            st.markdown(f"### {icon} {title}")
            st.markdown(content, unsafe_allow_html=True)
    
    def render_professional_metrics(self, metrics):
        cols = st.columns(len(metrics))
        for i, metric in enumerate(metrics):
            with cols[i]:
                st.metric(metric.get('label', 'Metric'), metric.get('value', '0'))
    
    def render_professional_alert(self, message, alert_type="info", title=None):
        if alert_type == "success":
            st.success(f"{title}: {message}" if title else message)
        elif alert_type == "warning":
            st.warning(f"{title}: {message}" if title else message)
        elif alert_type == "danger":
            st.error(f"{title}: {message}" if title else message)
        else:
            st.info(f"{title}: {message}" if title else message)
    
    def render_confidence_bar(self, confidence, label="Confidence"):
        st.progress(confidence, text=f"{label}: {confidence:.1%}")
    
    def render_professional_gauge(self, value, title, min_val=0, max_val=100, thresholds=None):
        st.metric(title, f"{value:.1f}")
        st.progress(value / max_val)
    
    def render_biomarker_table(self, biomarkers):
        if biomarkers:
            import pandas as pd
            df = pd.DataFrame(biomarkers).T
            st.dataframe(df)
        else:
            st.info("No biomarker data available")
    
    def render_loading_spinner(self, message="Processing..."):
        st.info(f"⚡ {message}")
    
    def render_professional_footer(self):
        st.markdown("---")
        st.markdown("© 2024 NeuroLens - AI-Driven Oculomotor Intelligence System")
    
    def render_navigation(self, current_page, pages):
        st.markdown("**Navigation:**")
        for key, name in pages.items():
            if key == current_page:
                st.markdown(f"**{name}** (current)")
            else:
                st.markdown(f"- {name}")