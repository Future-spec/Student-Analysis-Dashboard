"""
Student Performance Analysis Dashboard - Streamlit App
=======================================================

Main dashboard application with multiple pages:
1. Overview - Cohort-level statistics and insights
2. Student Analysis - Individual student deep-dive
3. Subject Analysis - Subject-wise performance trends
4. AI Guidance - Personalized AI-powered recommendations
5. Predictions - ML-based performance predictions
6. Concepts - SEM3-WI concept explanations
7. AI Chat - ChatGPT-like interface with file upload

WHY this structure:
- Modular pages for team presentation (4 people can each own a page)
- Clear separation of concerns
- Easy to explain each module's purpose
- Follows Streamlit best practices

CONCEPTS FROM SEM3-WI:
- Streamlit for web app (Week 2)
- Session state for persistence (Week 1: variables, state)
- Caching with @st.cache_data (Week 1: decorators)
- Data visualization with matplotlib/plotly (Week 2)
- Integration with custom modules (Week 1: imports, modules)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Any

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import custom modules
from student_performance_analyzer import (
    StudentPerformanceAnalyzer, 
    StudentProfile, 
    SubjectPerformance,
    PerformanceLevel,
    TrendDirection,
    load_analyzer,
    quick_analysis,
    cohort_summary
)
from ai_guidance_agent import (
    AIGuidanceAgent,
    StudentContext,
    GuidanceType,
    ResponseFormat,
    create_ai_agent
)

# Additional imports for advanced features
import base64
import mimetypes
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Student Performance Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .recommendation-high { border-left: 5px solid #e74c3c; padding-left: 1rem; margin: 0.5rem 0; }
    .recommendation-medium { border-left: 5px solid #f39c12; padding-left: 1rem; margin: 0.5rem 0; }
    .recommendation-low { border-left: 5px solid #27ae60; padding-left: 1rem; margin: 0.5rem 0; }
    .concept-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .user-message { background: #e3f2fd; }
    .assistant-message { background: #f3e5f5; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

def init_session_state():
    """Initialize all session state variables"""
    defaults = {
        'data_loaded': False,
        'analyzer': None,
        'ai_agent': None,
        'selected_student': None,
        'analysis_results': {},
        'ai_responses': {},
        'chat_messages': [],
        'uploaded_files': [],
        'data_path': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data(data_path: str) -> pd.DataFrame:
    """Load and cache student data"""
    return pd.read_csv(data_path)


def get_analyzer(data_path: str) -> StudentPerformanceAnalyzer:
    """Get or create analyzer instance"""
    return StudentPerformanceAnalyzer(data_path)


def get_ai_agent(api_key: str = None) -> AIGuidanceAgent:
    """Get or create AI agent instance"""
    return AIGuidanceAgent(api_key)


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():
    """Render sidebar with data loading and configuration"""
    st.sidebar.markdown("## 🎓 Student Performance Dashboard")
    st.sidebar.markdown("---")
    
    # Data Loading Section
    st.sidebar.markdown("### 📁 Data Source")
    
    # Default data path
    default_path = project_root / "files_extracted" / "student_marks_dataset.csv"
    if default_path.exists():
        data_path = str(default_path)
        if st.sidebar.button("📊 Load Default Dataset", use_container_width=True):
            with st.spinner("Loading data..."):
                try:
                    st.session_state.analyzer = get_analyzer(data_path)
                    st.session_state.analyzer.load_data()
                    st.session_state.data_loaded = True
                    st.session_state.data_path = data_path
                    st.success(f"Loaded {len(st.session_state.analyzer.students)} students")
                except Exception as e:
                    st.error(f"Error loading data: {e}")
    
    # File uploader for custom data
    uploaded_file = st.sidebar.file_uploader(
        "Or upload CSV file",
        type=['csv'],
        help="Upload a student marks CSV file"
    )
    
    if uploaded_file:
        with st.spinner("Loading uploaded data..."):
            try:
                # Save uploaded file temporarily
                temp_path = project_root / "temp_upload.csv"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                st.session_state.analyzer = get_analyzer(str(temp_path))
                st.session_state.analyzer.load_data()
                st.session_state.data_loaded = True
                st.session_state.data_path = str(temp_path)
                st.success(f"Loaded {len(st.session_state.analyzer.students)} students")
            except Exception as e:
                st.error(f"Error loading data: {e}")
    
    st.sidebar.markdown("---")
    
    # Student Selection
    if st.session_state.data_loaded and st.session_state.analyzer:
        st.sidebar.markdown("### 👤 Select Student")
        student_ids = [s.student_id for s in st.session_state.analyzer.students]
        selected = st.sidebar.selectbox(
            "Student ID",
            student_ids,
            index=0 if student_ids else None
        )
        st.session_state.selected_student = selected
        
        # Quick stats for selected student
        if selected:
            student_profile = next(
                (s for s in st.session_state.analyzer.students if s.student_id == selected),
                None
            )
            if student_profile:
                st.sidebar.markdown(f"**Class:** {student_profile.class_level}")
                st.sidebar.markdown(f"**Gender:** {student_profile.gender}")
                st.sidebar.markdown(f"**Study Hours:** {student_profile.study_hours}/day")
                st.sidebar.markdown(f"**Attendance:** {student_profile.attendance}%")
    
    st.sidebar.markdown("---")
    
    # AI Configuration
    st.sidebar.markdown("### 🤖 AI Agent Configuration")
    api_key = st.sidebar.text_input(
        "Google API Key",
        type="password",
        value="",
        help="Enter your Google Generative AI API key (or set via Streamlit secrets)"
    )
    
    if st.sidebar.button("Initialize AI Agent", use_container_width=True):
        with st.spinner("Initializing AI..."):
            st.session_state.ai_agent = get_ai_agent(api_key if api_key else None)
            st.success("AI Agent ready!")
    
    # AI Status
    if st.session_state.ai_agent:
        st.sidebar.markdown("✅ **AI Agent: Active**")
        stats = st.session_state.ai_agent.get_usage_stats()
        st.sidebar.caption(f"Requests: {stats['total_requests']} | Cache hits: {stats['cache_hits']}")
    else:
        st.sidebar.markdown("⚠️ **AI Agent: Not initialized**")
    
    st.sidebar.markdown("---")
    
    # Info
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.info(
        "This dashboard analyzes student performance using "
        "statistical tests, ML predictions, and AI guidance. "
        "Built for SEM3-WI 2-week session."
    )


# ============================================================
# PAGE: OVERVIEW
# ============================================================

def render_overview_page():
    """Render cohort overview page"""
    st.markdown('<h1 class="main-header">📊 Cohort Overview</h1>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or not st.session_state.analyzer:
        st.info("👈 Please load data from the sidebar")
        return
    
    analyzer = st.session_state.analyzer
    cohort = analyzer.analyze_cohort()
    
    # Key Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Students",
            cohort['total_students'],
            help="Number of students in dataset"
        )
    
    with col2:
        st.metric(
            "Avg Performance",
            f"{cohort['overall_average']:.1f}%",
            help="Average percentage across all subjects"
        )
    
    with col3:
        st.metric(
            "Avg Improvement",
            f"{cohort['avg_improvement']:.2f}%",
            delta=f"{cohort['avg_improvement']:.2f}%",
            help="Average improvement from previous to current"
        )
    
    with col4:
        improved = cohort['improved_count']
        declined = cohort['declined_count']
        st.metric(
            "Improved/Declined",
            f"{improved}/{declined}",
            delta=f"{improved - declined} net",
            help="Students who improved vs declined"
        )
    
    st.markdown("---")
    
    # Subject Performance Comparison
    st.markdown('<h2 class="sub-header">📚 Subject Performance (Previous vs Current)</h2>', unsafe_allow_html=True)
    
    subject_data = cohort['subject_averages']
    if subject_data:
        subjects = list(subject_data.keys())
        prev_scores = [subject_data[s]['previous_avg'] for s in subjects]
        curr_scores = [subject_data[s]['current_avg'] for s in subjects]
        improvements = [subject_data[s]['improvement'] for s in subjects]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Previous',
            x=subjects,
            y=prev_scores,
            marker_color='#ff7f0e',
            opacity=0.7
        ))
        fig.add_trace(go.Bar(
            name='Current',
            x=subjects,
            y=curr_scores,
            marker_color='#1f77b4'
        ))
        fig.update_layout(
            barmode='group',
            title="Subject-wise Average Scores",
            yaxis_title="Average Score (%)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Improvement table
        st.markdown("#### 📈 Subject Improvements")
        imp_df = pd.DataFrame({
            'Subject': subjects,
            'Previous Avg': [f"{s:.1f}%" for s in prev_scores],
            'Current Avg': [f"{s:.1f}%" for s in curr_scores],
            'Improvement': [f"{i:+.2f}%" for i in improvements]
        })
        st.dataframe(imp_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Performance Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<h3 class="sub-header">📊 Performance Distribution</h3>', unsafe_allow_html=True)
        dist = cohort['performance_distribution']
        fig = px.pie(
            values=list(dist.values()),
            names=list(dist.keys()),
            title="Performance Levels",
            color_discrete_map={
                'Excellent': '#27ae60',
                'Good': '#2ecc71',
                'Average': '#f39c12',
                'Below Average': '#e67e22',
                'Needs Improvement': '#e74c3c'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<h3 class="sub-header">📊 Wellbeing Impact</h3>', unsafe_allow_html=True)
        wellbeing = cohort['wellbeing_correlations']
        if wellbeing:
            fig = go.Figure()
            factors = list(wellbeing.keys())
            correlations = [wellbeing[f]['correlation'] for f in factors]
            p_values = [wellbeing[f]['p_value'] for f in factors]
            
            colors = ['#27ae60' if c > 0 else '#e74c3c' for c in correlations]
            fig.add_trace(go.Bar(
                x=factors,
                y=correlations,
                marker_color=colors,
                text=[f"r={c:.3f}" for c in correlations],
                textposition='auto'
            ))
            fig.update_layout(
                title="Correlation with Performance",
                yaxis_title="Pearson Correlation",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Statistical Test Results
    st.markdown('<h2 class="sub-header">📐 Statistical Test Results</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Wilcoxon Signed-Rank Test (Paired)")
        wilcoxon = cohort['wilcoxon_test']
        st.metric("Statistic", f"{wilcoxon['statistic']:.2f}")
        st.metric("P-value", f"{wilcoxon['p_value']:.6f}")
        st.caption("Significant improvement" if wilcoxon['significant'] else "No significant improvement")
    
    with col2:
        st.markdown("#### ANOVA (Stress Level Groups)")
        anova = cohort['anova_stress']
        st.metric("F-statistic", f"{anova['f_statistic']:.2f}")
        st.metric("P-value", f"{anova['p_value']:.6f}")
        st.caption("Significant difference" if anova['significant'] else "No significant difference")


# ============================================================
# PAGE: STUDENT ANALYSIS
# ============================================================

def render_student_analysis_page():
    """Render individual student analysis page"""
    st.markdown('<h1 class="main-header">👤 Student Analysis</h1>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or not st.session_state.selected_student:
        st.info("👈 Please load data and select a student from the sidebar")
        return
    
    analyzer = st.session_state.analyzer
    student_id = st.session_state.selected_student
    
    # Get or compute analysis
    if student_id not in st.session_state.analysis_results:
        with st.spinner("Analyzing student..."):
            st.session_state.analysis_results[student_id] = analyzer.analyze_individual(student_id)
    
    analysis = st.session_state.analysis_results[student_id]
    profile = analysis['profile']
    subjects = analysis['subject_analysis']
    overall = analysis['overall_performance']
    
    # Student Header
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Student ID", profile['student_id'])
    with col2:
        st.metric("Class", profile['class'])
    with col3:
        st.metric("Gender", profile['gender'])
    with col4:
        st.metric("Avg Performance", f"{overall['average_percentage']:.1f}%")
    
    st.markdown("---")
    
    # Subject Performance Table
    st.markdown('<h2 class="sub-header">📚 Subject-wise Performance</h2>', unsafe_allow_html=True)
    
    subject_rows = []
    for subj in subjects:
        subject_rows.append({
            'Subject': subj['subject'],
            'Previous': f"{subj['previous_score']:.1f}",
            'Current': f"{subj['current_score']:.1f}",
            'Change': f"{subj['improvement']:+.1f}",
            'Trend': subj['trend'].value,
            'Level': subj['performance_level'].value,
            'Percentile': f"{subj['percentile']:.0f}%"
        })
    
    subj_df = pd.DataFrame(subject_rows)
    st.dataframe(subj_df, use_container_width=True, hide_index=True)
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<h3 class="sub-header">📊 Score Comparison</h3>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Previous',
            x=[s['subject'] for s in subjects],
            y=[s['previous_score'] for s in subjects],
            marker_color='#ff7f0e'
        ))
        fig.add_trace(go.Bar(
            name='Current',
            x=[s['subject'] for s in subjects],
            y=[s['current_score'] for s in subjects],
            marker_color='#1f77b4'
        ))
        fig.update_layout(barmode='group', yaxis_title="Score", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<h3 class="sub-header">🎯 Performance Radar</h3>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[s['current_score'] for s in subjects],
            theta=[s['subject'] for s in subjects],
            fill='toself',
            name='Current',
            line_color='#1f77b4'
        ))
        fig.add_trace(go.Scatterpolar(
            r=[s['previous_score'] for s in subjects],
            theta=[s['subject'] for s in subjects],
            fill='toself',
            name='Previous',
            line_color='#ff7f0e',
            opacity=0.5
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Weak/Strong Areas
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<h3 class="sub-header">🔴 Weak Areas</h3>', unsafe_allow_html=True)
        for area in analysis['weak_areas']:
            st.markdown(f'<div class="recommendation-high">⚠️ {area}</div>', unsafe_allow_html=True)
        if not analysis['weak_areas']:
            st.success("No weak areas identified!")
    
    with col2:
        st.markdown('<h3 class="sub-header">🟢 Strong Areas</h3>', unsafe_allow_html=True)
        for area in analysis['strong_areas']:
            st.markdown(f'<div class="recommendation-low">✅ {area}</div>', unsafe_allow_html=True)
        if not analysis['strong_areas']:
            st.info("No strong areas identified.")
    
    with col3:
        st.markdown('<h3 class="sub-header">📉 Declining Subjects</h3>', unsafe_allow_html=True)
        for area in analysis['declining_subjects']:
            st.markdown(f'<div class="recommendation-medium">📉 {area}</div>', unsafe_allow_html=True)
        if not analysis['declining_subjects']:
            st.success("No declining subjects!")
    
    st.markdown("---")
    
    # Recommendations
    st.markdown('<h2 class="sub-header">💡 Personalized Recommendations</h2>', unsafe_allow_html=True)
    
    for rec in analysis['recommendations']:
        priority_class = f"recommendation-{rec['priority'].lower()}"
        st.markdown(
            f'<div class="{priority_class}">'
            f'<strong>{rec["subject"]}</strong> (Priority: {rec["priority"]})<br>'
            f'{rec["action"]}<br>'
            f'<small>Reason: {rec["reason"]}</small>'
            f'</div>',
            unsafe_allow_html=True
        )
    
    # Wellbeing Info
    st.markdown("---")
    st.markdown('<h2 class="sub-header">🧘 Wellbeing Profile</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Study Hours", f"{profile['study_hours']}/day")
    with col2:
        st.metric("Attendance", f"{profile['attendance']}%")
    with col3:
        st.metric("Sleep", f"{profile['sleep_hours']} hrs")
    with col4:
        st.metric("Screen Time", f"{profile['screen_time']} hrs")
    with col5:
        st.metric("Physical Activity", f"{profile['physical_activity']} hrs/week")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Stress Level", profile['stress_level'])
    with col2:
        st.metric("Exam Anxiety", profile['exam_anxiety'])


# ============================================================
# PAGE: SUBJECT ANALYSIS
# ============================================================

def render_subject_analysis_page():
    """Render subject-wise analysis page"""
    st.markdown('<h1 class="main-header">📚 Subject Analysis</h1>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or not st.session_state.analyzer:
        st.info("👈 Please load data from the sidebar")
        return
    
    analyzer = st.session_state.analyzer
    df = analyzer.students
    
    # Subject selector
    subjects = ['Maths', 'Science', 'English', 'Hindi', 'Social Science']
    selected_subject = st.selectbox("Select Subject", subjects)
    
    prev_col = f"{selected_subject}_Previous"
    curr_col = f"{selected_subject}_Current"
    
    st.markdown(f'<h2 class="sub-header">📊 {selected_subject} Analysis</h2>', unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg Previous", f"{df[prev_col].mean():.1f}")
    with col2:
        st.metric("Avg Current", f"{df[curr_col].mean():.1f}")
    with col3:
        st.metric("Improvement", f"{df[curr_col].mean() - df[prev_col].mean():+.1f}")
    with col4:
        st.metric("Std Dev", f"{df[curr_col].std():.1f}")
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<h3 class="sub-header">📈 Score Distribution</h3>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[prev_col],
            name='Previous',
            opacity=0.7,
            marker_color='#ff7f0e',
            nbinsx=20
        ))
        fig.add_trace(go.Histogram(
            x=df[curr_col],
            name='Current',
            opacity=0.7,
            marker_color='#1f77b4',
            nbinsx=20
        ))
        fig.update_layout(barmode='overlay', xaxis_title="Score", yaxis_title="Count", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<h3 class="sub-header">📊 Box Plot</h3>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Box(y=df[prev_col], name='Previous', marker_color='#ff7f0e'))
        fig.add_trace(go.Box(y=df[curr_col], name='Current', marker_color='#1f77b4'))
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Scatter plots
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<h3 class="sub-header">📚 Study Hours vs Performance</h3>', unsafe_allow_html=True)
        fig = px.scatter(
            df, x='Study_Hours_Per_Day', y=curr_col,
            color='Stress_Level', size='Attendance_Percent',
            hover_data=['Student_ID', 'Class'],
            title=f"Study Hours vs {selected_subject} Current Score"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<h3 class="sub-header">📊 Attendance vs Performance</h3>', unsafe_allow_html=True)
        fig = px.scatter(
            df, x='Attendance_Percent', y=curr_col,
            color='Stress_Level', size='Study_Hours_Per_Day',
            hover_data=['Student_ID', 'Class'],
            title=f"Attendance vs {selected_subject} Current Score"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Cross-subject radar for all students (average)
    st.markdown('<h2 class="sub-header">🎯 Cross-Subject Comparison (Cohort Average)</h2>', unsafe_allow_html=True)
    
    prev_cols = [f"{s}_Previous" for s in subjects]
    curr_cols = [f"{s}_Current" for s in subjects]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[df[c].mean() for c in curr_cols],
        theta=subjects,
        fill='toself',
        name='Current Average',
        line_color='#1f77b4'
    ))
    fig.add_trace(go.Scatterpolar(
        r=[df[c].mean() for c in prev_cols],
        theta=subjects,
        fill='toself',
        name='Previous Average',
        line_color='#ff7f0e',
        opacity=0.5
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: AI GUIDANCE
# ============================================================

def render_ai_guidance_page():
    """Render AI-powered guidance page"""
    st.markdown('<h1 class="main-header">🤖 AI Guidance Agent</h1>', unsafe_allow_html=True)
    
    if not st.session_state.ai_agent:
        st.warning("⚠️ AI Agent not initialized. Please configure API key in sidebar.")
        if st.button("Initialize with Default Key"):
            st.session_state.ai_agent = get_ai_agent()
            st.rerun()
        return
    
    if not st.session_state.data_loaded or not st.session_state.selected_student:
        st.info("👈 Please load data and select a student from the sidebar")
        return
    
    analyzer = st.session_state.analyzer
    student_id = st.session_state.selected_student
    analysis = st.session_state.analysis_results.get(student_id, analyzer.analyze_individual(student_id))
    
    # Build student context for AI
    profile = analysis['profile']
    subjects = analysis['subject_analysis']
    
    context = StudentContext(
        student_id=student_id,
        class_level=profile['class'],
        subjects=subjects,
        overall_performance=analysis['overall_performance']['average_percentage'],
        weak_subjects=analysis['weak_areas'],
        strong_subjects=analysis['strong_areas'],
        study_hours=profile['study_hours'],
        attendance=profile['attendance'],
        sleep_hours=profile['sleep_hours'],
        screen_time=profile['screen_time'],
        physical_activity=profile['physical_activity'],
        stress_level=profile['stress_level'],
        exam_anxiety=profile['exam_anxiety']
    )
    
    # Guidance type selector
    guidance_type = st.radio(
        "Select Guidance Type:",
        ["📊 Performance Analysis", "📅 Study Plan", "💪 Motivation", 
         "🧘 Stress Management", "📚 Subject-Specific", "❓ Ask a Question"],
        horizontal=True
    )
    
    # Generate guidance
    if guidance_type == "📊 Performance Analysis":
        if st.button("Generate Performance Analysis", type="primary"):
            with st.spinner("AI analyzing performance..."):
                response = st.session_state.ai_agent.generate_performance_analysis(context)
                st.session_state.ai_responses['performance'] = response
        
        if 'performance' in st.session_state.ai_responses:
            resp = st.session_state.ai_responses['performance']
            st.markdown("### 📋 AI Performance Analysis")
            st.markdown(resp.content)
            st.caption(f"Confidence: {resp.confidence:.0%} | Model: {resp.model}")
    
    elif guidance_type == "📅 Study Plan":
        weeks = st.slider("Plan Duration (weeks)", 2, 8, 4)
        if st.button("Generate Study Plan", type="primary"):
            with st.spinner("AI creating study plan..."):
                response = st.session_state.ai_agent.generate_study_plan(context, weeks)
                st.session_state.ai_responses['study_plan'] = response
        
        if 'study_plan' in st.session_state.ai_responses:
            resp = st.session_state.ai_responses['study_plan']
            st.markdown("### 📅 AI Study Plan")
            st.markdown(resp.content)
            st.caption(f"Confidence: {resp.confidence:.0%} | Model: {resp.model}")
    
    elif guidance_type == "💪 Motivation":
        if st.button("Generate Motivation", type="primary"):
            with st.spinner("AI generating motivation..."):
                response = st.session_state.ai_agent.generate_motivation(context)
                st.session_state.ai_responses['motivation'] = response
        
        if 'motivation' in st.session_state.ai_responses:
            resp = st.session_state.ai_responses['motivation']
            st.markdown("### 💪 AI Motivation")
            st.markdown(resp.content)
            st.caption(f"Confidence: {resp.confidence:.0%} | Model: {resp.model}")
    
    elif guidance_type == "🧘 Stress Management":
        if st.button("Generate Stress Guidance", type="primary"):
            with st.spinner("AI generating stress guidance..."):
                response = st.session_state.ai_agent.generate_stress_guidance(context)
                st.session_state.ai_responses['stress'] = response
        
        if 'stress' in st.session_state.ai_responses:
            resp = st.session_state.ai_responses['stress']
            st.markdown("### 🧘 AI Stress Management Guidance")
            st.markdown(resp.content)
            st.caption(f"Confidence: {resp.confidence:.0%} | Model: {resp.model}")
    
    elif guidance_type == "📚 Subject-Specific":
        subject = st.selectbox("Select Subject", [s['subject'] for s in subjects])
        if st.button("Generate Subject Guidance", type="primary"):
            with st.spinner("AI generating subject guidance..."):
                response = st.session_state.ai_agent.generate_subject_guidance(context, subject)
                st.session_state.ai_responses[f'subject_{subject}'] = response
        
        key = f'subject_{subject}'
        if key in st.session_state.ai_responses:
            resp = st.session_state.ai_responses[key]
            st.markdown(f"### 📚 AI Guidance for {subject}")
            st.markdown(resp.content)
            st.caption(f"Confidence: {resp.confidence:.0%} | Model: {resp.model}")
    
    elif guidance_type == "❓ Ask a Question":
        question = st.text_area("Your Question", placeholder="Ask anything about the student's performance...")
        if st.button("Ask AI", type="primary") and question:
            with st.spinner("AI thinking..."):
                response = st.session_state.ai_agent.answer_question(question, context)
                st.session_state.ai_responses['question'] = response
        
        if 'question' in st.session_state.ai_responses:
            resp = st.session_state.ai_responses['question']
            st.markdown("### ❓ AI Answer")
            st.markdown(resp.content)
            st.caption(f"Confidence: {resp.confidence:.0%} | Model: {resp.model}")


# ============================================================
# PAGE: AI CHAT (Advanced ChatGPT-like Interface)
# ============================================================

def render_ai_chat_page():
    """Render advanced AI chat page with file upload and conversation history"""
    st.markdown('<h1 class="main-header">💬 AI Chat Assistant</h1>', unsafe_allow_html=True)
    st.markdown("*ChatGPT-like interface with file upload, conversation history, and student context*")
    
    if not st.session_state.ai_agent:
        st.warning("⚠️ AI Agent not initialized. Please configure API key in sidebar.")
        if st.button("Initialize with Default Key"):
            st.session_state.ai_agent = get_ai_agent()
            st.rerun()
        return
    
    agent = st.session_state.ai_agent
    
    # Initialize chat history in session state
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    
    # Sidebar for chat controls
    with st.sidebar:
        st.markdown("### 💬 Chat Controls")
        
        # Student context toggle
        use_student_context = st.checkbox("Use Selected Student Context", value=True)
        
        # File uploader
        st.markdown("#### 📎 Upload Files")
        uploaded_file = st.file_uploader(
            "Upload file for analysis",
            type=['csv', 'json', 'txt', 'md', 'pdf', 'png', 'jpg', 'jpeg', 'py', 'js', 'html', 'css'],
            help="Supported: CSV, JSON, Text, PDF, Images, Code files"
        )
        
        if uploaded_file:
            file_bytes = uploaded_file.read()
            mime_type = uploaded_file.type or mimetypes.guess_type(uploaded_file.name)[0]
            
            with st.spinner("Processing file..."):
                file_result = agent.process_uploaded_file(file_bytes, uploaded_file.name, mime_type)
                st.session_state.uploaded_files.append(file_result)
                st.success(f"✅ Processed: {uploaded_file.name}")
                
                # Show file summary
                if file_result.get('summary'):
                    st.info(file_result['summary'])
        
        # Show uploaded files
        if st.session_state.uploaded_files:
            st.markdown("**Uploaded Files:**")
            for i, f in enumerate(st.session_state.uploaded_files):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.caption(f"📄 {f['filename']}")
                with col2:
                    if st.button("🗑️", key=f"del_file_{i}"):
                        st.session_state.uploaded_files.pop(i)
                        st.rerun()
        
        # Chat history controls
        st.markdown("#### 📜 History")
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_messages = []
            agent.clear_history()
            st.rerun()
        
        if st.button("💾 Export Conversation"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"conversation_{timestamp}.json"
            agent.export_conversation(filepath)
            st.success(f"Exported to {filepath}")
        
        # AI Stats
        with st.expander("📊 AI Stats"):
            stats = agent.get_usage_stats()
            st.json(stats)
    
    # Main chat area
    st.markdown("---")
    
    # Display chat messages
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])
                if msg.get('metadata'):
                    with st.expander("📋 Metadata"):
                        st.json(msg['metadata'])
    
    # Chat input
    user_input = st.chat_input("Ask me anything about student performance, upload files for analysis, or request guidance...")
    
    if user_input:
        # Add user message
        st.session_state.chat_messages.append({
            'role': 'user',
            'content': user_input,
            'timestamp': datetime.now().isoformat()
        })
        
        # Build context
        context = None
        if use_student_context and st.session_state.selected_student and st.session_state.data_loaded:
            analyzer = st.session_state.analyzer
            student_id = st.session_state.selected_student
            analysis = st.session_state.analysis_results.get(student_id, analyzer.analyze_individual(student_id))
            
            profile = analysis['profile']
            subjects = analysis['subject_analysis']
            
            context = StudentContext(
                student_id=student_id,
                class_level=profile['class'],
                subjects=subjects,
                overall_performance=analysis['overall_performance']['average_percentage'],
                weak_subjects=analysis['weak_areas'],
                strong_subjects=analysis['strong_areas'],
                study_hours=profile['study_hours'],
                attendance=profile['attendance'],
                sleep_hours=profile['sleep_hours'],
                screen_time=profile['screen_time'],
                physical_activity=profile['physical_activity'],
                stress_level=profile['stress_level'],
                exam_anxiety=profile['exam_anxiety']
            )
        
        # Get AI response
        with st.spinner("AI thinking..."):
            response = agent.chat(
                user_input, 
                context=context, 
                file_results=st.session_state.uploaded_files if st.session_state.uploaded_files else None
            )
        
        # Add assistant response
        st.session_state.chat_messages.append({
            'role': 'assistant',
            'content': response.content,
            'timestamp': datetime.now().isoformat(),
            'metadata': response.metadata
        })
        
        st.rerun()
    
    # Quick action buttons
    st.markdown("### ⚡ Quick Actions")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📊 Analyze Performance", use_container_width=True):
            quick_msg = "Provide a comprehensive performance analysis for the current student"
            st.session_state.chat_messages.append({'role': 'user', 'content': quick_msg, 'timestamp': datetime.now().isoformat()})
            with st.spinner("Analyzing..."):
                response = agent.chat(quick_msg, context=context, file_results=st.session_state.uploaded_files if st.session_state.uploaded_files else None)
            st.session_state.chat_messages.append({'role': 'assistant', 'content': response.content, 'timestamp': datetime.now().isoformat(), 'metadata': response.metadata})
            st.rerun()
    
    with col2:
        if st.button("📅 Create Study Plan", use_container_width=True):
            quick_msg = "Create a personalized 4-week study plan for this student"
            st.session_state.chat_messages.append({'role': 'user', 'content': quick_msg, 'timestamp': datetime.now().isoformat()})
            with st.spinner("Creating plan..."):
                response = agent.chat(quick_msg, context=context, file_results=st.session_state.uploaded_files if st.session_state.uploaded_files else None)
            st.session_state.chat_messages.append({'role': 'assistant', 'content': response.content, 'timestamp': datetime.now().isoformat(), 'metadata': response.metadata})
            st.rerun()
    
    with col3:
        if st.button("🧘 Stress Help", use_container_width=True):
            quick_msg = "Provide stress management and exam anxiety guidance"
            st.session_state.chat_messages.append({'role': 'user', 'content': quick_msg, 'timestamp': datetime.now().isoformat()})
            with st.spinner("Generating guidance..."):
                response = agent.chat(quick_msg, context=context, file_results=st.session_state.uploaded_files if st.session_state.uploaded_files else None)
            st.session_state.chat_messages.append({'role': 'assistant', 'content': response.content, 'timestamp': datetime.now().isoformat(), 'metadata': response.metadata})
            st.rerun()
    
    with col4:
        if st.button("📈 Generate Report", use_container_width=True):
            quick_msg = "Generate a comprehensive student performance report"
            st.session_state.chat_messages.append({'role': 'user', 'content': quick_msg, 'timestamp': datetime.now().isoformat()})
            with st.spinner("Generating report..."):
                if context:
                    response = agent.generate_comprehensive_report(context, st.session_state.uploaded_files if st.session_state.uploaded_files else None)
                else:
                    response = agent.chat(quick_msg, context=context, file_results=st.session_state.uploaded_files if st.session_state.uploaded_files else None)
            st.session_state.chat_messages.append({'role': 'assistant', 'content': response.content, 'timestamp': datetime.now().isoformat(), 'metadata': response.metadata})
            st.rerun()


# ============================================================
# PAGE: PREDICTIONS
# ============================================================

def render_predictions_page():
    """Render ML predictions page"""
    st.markdown('<h1 class="main-header">🔮 ML Predictions</h1>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded or not st.session_state.analyzer:
        st.info("👈 Please load data from the sidebar")
        return
    
    analyzer = st.session_state.analyzer
    
    # Train models if not already done
    if 'ml_results' not in st.session_state:
        with st.spinner("Training ML models..."):
            st.session_state.ml_results = analyzer.train_prediction_models()
    
    ml_results = st.session_state.ml_results
    
    # Model Comparison
    st.markdown('<h2 class="sub-header">📊 Model Comparison</h2>', unsafe_allow_html=True)
    
    comparison = ml_results['model_comparison']
    comp_df = pd.DataFrame(comparison).T
    comp_df = comp_df.round(4)
    st.dataframe(comp_df, use_container_width=True)
    
    # Best model - map internal name to display name
    best_model_internal = ml_results['best_model']
    model_name_map = {
        'GradientBoostingRegressor': 'Gradient Boosting',
        'RandomForestRegressor': 'Random Forest',
        'Ridge': 'Ridge Regression',
        'LinearRegression': 'Linear Regression'
    }
    best_model_name = model_name_map.get(best_model_internal, best_model_internal)
    best_cv_r2 = comparison[best_model_name]['cv_r2_mean']
    st.success(f"🏆 Best Model: **{best_model_name}** (CV R² = {best_cv_r2:.4f})")
    
    st.markdown("---")
    
    # Feature Importance
    st.markdown('<h2 class="sub-header">🎯 Feature Importance</h2>', unsafe_allow_html=True)
    
    importance = ml_results['feature_importance']
    if importance:
        imp_df = pd.DataFrame({
            'Feature': list(importance.keys()),
            'Importance': list(importance.values())
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(
            imp_df, x='Importance', y='Feature',
            orientation='h',
            title="Feature Importance (Gradient Boosting)",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Individual Prediction
    st.markdown('<h2 class="sub-header">👤 Individual Prediction</h2>', unsafe_allow_html=True)
    
    if st.session_state.selected_student:
        student_id = st.session_state.selected_student
        
        if st.button("Predict Improvement", type="primary"):
            with st.spinner("Predicting..."):
                prediction = analyzer.predict_improvement(student_id)
                st.session_state.prediction_result = prediction
        
        if 'prediction_result' in st.session_state:
            pred = st.session_state.prediction_result
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Current Avg", f"{pred['current_average']:.1f}%")
            with col2:
                st.metric("Predicted Avg", f"{pred['predicted_average']:.1f}%")
            with col3:
                st.metric("Expected Change", f"{pred['improvement']:+.1f}%")
            
            st.caption(f"Model: {pred['model_used']} | Confidence: {pred['confidence']:.0%}")
    else:
        st.info("Select a student from sidebar for individual prediction")


# ============================================================
# PAGE: CONCEPTS
# ============================================================

def render_concepts_page():
    """Render SEM3-WI concepts explanation page"""
    st.markdown('<h1 class="main-header">📚 SEM3-WI Concepts Explained</h1>', unsafe_allow_html=True)
    st.markdown("""
    This page explains **WHAT** each concept/module is and **WHY** it's used in this project.
    These concepts were covered in the 2-week SEM3-WI session.
    """)
    
    # Initialize AI agent for explanations if needed
    if not st.session_state.ai_agent:
        st.session_state.ai_agent = get_ai_agent()
    
    agent = st.session_state.ai_agent
    
    # Concept categories
    categories = {
        "📊 Data Analysis": ["pandas", "numpy", "data_cleaning", "file_io"],
        "📈 Visualization": ["matplotlib", "seaborn"],
        "🤖 Machine Learning": ["scikit-learn", "preprocessing", "model_evaluation"],
        "📐 Statistics": ["statistical_tests"],
        "🌐 Web App": ["streamlit", "session_state", "caching"],
        "💻 Programming": ["functions", "decorators", "error_handling", "classes_oop"]
    }
    
    # Search
    search = st.text_input("🔍 Search concepts", placeholder="Type to filter...")
    
    # Display concepts
    for category, concepts in categories.items():
        with st.expander(category, expanded=True):
            for concept_key in concepts:
                if search and search.lower() not in concept_key.lower():
                    continue
                
                if st.button(f"📖 {concept_key.replace('_', ' ').title()}", key=f"concept_{concept_key}"):
                    with st.spinner("Generating explanation..."):
                        explanation = agent.explain_concept(concept_key)
                        st.session_state[f"concept_explanation_{concept_key}"] = explanation
                
                if f"concept_explanation_{concept_key}" in st.session_state:
                    exp = st.session_state[f"concept_explanation_{concept_key}"]
                    st.markdown(f"""
                    <div class="concept-card">
                        <h4>{exp['concept'].replace('_', ' ').title()}</h4>
                        <p><strong>What:</strong> {exp['what']}</p>
                        <p><strong>Why:</strong> {exp['why']}</p>
                        <p><strong>Example:</strong> <code>{exp['example']}</code></p>
                        <p><strong>Week:</strong> {exp['week']}</p>
                    </div>
                    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Team Presentation Guide
    st.markdown('<h2 class="sub-header">👥 Team Presentation Guide (4 People)</h2>', unsafe_allow_html=True)
    
    team_guide = """
    | Person | Focus Area | Module | Key Talking Points | Time |
    |--------|------------|--------|-------------------|------|
    | **1** | Data & Analysis | `student_performance_analyzer.py` | Data loading, cohort/individual analysis, statistical tests (Wilcoxon, ANOVA), wellbeing correlations | 5-7 min |
    | **2** | Machine Learning | `student_performance_analyzer.py` (ML) | Feature engineering, preprocessing pipeline, 4-model comparison, cross-validation, feature importance | 5-7 min |
    | **3** | AI Integration | `ai_guidance_agent.py` | Gemini API, prompt engineering, 6 guidance types, caching, fallback responses, file processing | 5-7 min |
    | **4** | Dashboard & Viz | `dashboard_app.py` | Streamlit architecture, 7 pages, session state, Plotly charts, AI chat interface, deployment | 5-7 min |
    """
    st.markdown(team_guide)
    
    st.markdown("---")
    st.markdown("### 🎯 Key Questions to Answer")
    st.markdown("""
    1. **WHAT** does each module do? (Single responsibility)
    2. **WHY** was this concept/module chosen? (Problem it solves)
    3. **HOW** does it integrate with other parts? (Data flow)
    4. **DEMO** each page live during presentation
    """)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    """Main application entry point"""
    init_session_state()
    render_sidebar()
    
    # Navigation
    pages = {
        "📊 Overview": render_overview_page,
        "👤 Student Analysis": render_student_analysis_page,
        "📚 Subject Analysis": render_subject_analysis_page,
        "🤖 AI Guidance": render_ai_guidance_page,
        "💬 AI Chat": render_ai_chat_page,
        "🔮 Predictions": render_predictions_page,
        "📚 Concepts": render_concepts_page
    }
    
    # Page selector in sidebar or tabs
    st.sidebar.markdown("---")
    page = st.sidebar.radio("📄 Navigate", list(pages.keys()))
    
    # Render selected page
    pages[page]()


if __name__ == "__main__":
    main()