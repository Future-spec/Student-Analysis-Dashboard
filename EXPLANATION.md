# SEM3-WI Student Performance Analysis Dashboard - Complete Explanation

## Project Overview

This is a comprehensive **Student Performance Analysis Dashboard** built for the SEM3-WI 2-week session. It analyzes student exam/practical marks, provides AI-powered personalized guidance using Google Gemini, predicts future performance with machine learning, and explains all concepts used — designed for a 4-person team presentation.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    dashboard_app.py (Main)                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐ │
│  │ Overview │ │ Student  │ │ Subject  │ │ AI       │ │Predic │ │
│  │          │ │ Analysis │ │ Analysis │ │ Guidance │ │tions  │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └───────┘ │
│  ┌──────────┐ ┌──────────┐                                        │
│  │ Concepts │ │ AI Chat  │                                        │
│  └──────────┘ └──────────┘                                        │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
┌─────────────────────┐ ┌─────────────┐ ┌─────────────────┐
│student_performance_ │ │ai_guidance_ │ │   Data Files    │
│analyzer.py          │ │agent.py     │ │                 │
│                     │ │             │ │ student_marks_  │
│ • Data loading      │ │ • Gemini AI │ │ dataset.csv     │
│ • Cohort analysis   │ │ • 6 guidance│ │ (1000 students) │
│ • Individual analysis│ │   types     │ │                 │
│ • Statistical tests │ │ • File proc │ │                 │
│ • ML pipeline (4    │ │ • Chat hist │ │                 │
│   models, 5-fold CV)│ │ • Streaming │ │                 │
└─────────────────────┘ └─────────────┘ └─────────────────┘
```

---

## Module 1: student_performance_analyzer.py (Core Analysis Engine)

### WHAT it does:
- Loads and validates student marks data (CSV)
- Performs cohort-level statistical analysis
- Performs individual student deep-dive analysis
- Runs statistical tests (Wilcoxon, ANOVA, Pearson correlations)
- Trains and compares 4 ML models with 5-fold cross-validation
- Makes individual performance predictions

### WHY each component:

| Component | Problem Solved | SEM3-WI Concept |
|-----------|---------------|-----------------|
| `StudentProfile` dataclass | Structured student data | Week 1: Classes, dataclasses |
| `SubjectPerformance` dataclass | Per-subject metrics with trends | Week 1: Classes, enums |
| `load_data()` with validation | Robust data ingestion | Week 1: File I/O, error handling |
| `analyze_cohort()` | Overall class insights | Week 2: pandas groupby, statistics |
| `analyze_individual()` | Per-student deep dive | Week 2: pandas filtering, numpy |
| Wilcoxon signed-rank test | Paired before/after comparison | Week 2: scipy.stats |
| ANOVA | Group differences (stress levels) | Week 2: scipy.stats |
| Pearson correlations | Wellbeing ↔ Performance links | Week 2: numpy/scipy |
| ML Pipeline (ColumnTransformer) | Feature preprocessing | Week 2: sklearn Pipeline |
| 4 Models + 5-fold CV | Robust model selection | Week 2: sklearn model_selection |
| Feature importance | Explainable predictions | Week 2: sklearn inspection |

### Key Classes:

```python
@dataclass
class StudentProfile:
    student_id: str
    class_level: int
    gender: str
    study_hours: float
    attendance: float
    sleep_hours: float
    screen_time: float
    physical_activity: float
    stress_level: str
    exam_anxiety: str

@dataclass  
class SubjectPerformance:
    subject: str
    previous_score: float
    current_score: float
    improvement: float
    trend: TrendDirection  # IMPROVING/DECLINING/STABLE
    performance_level: PerformanceLevel  # EXCELLENT/GOOD/AVERAGE/BELOW_AVERAGE/NEEDS_IMPROVEMENT
    percentile: float
```

### Statistical Tests Explained:

1. **Wilcoxon Signed-Rank Test**: Non-parametric test for paired samples (previous vs current marks). Tests if median improvement ≠ 0.
2. **ANOVA (One-way)**: Tests if mean performance differs across stress level groups (Low/Medium/High).
3. **Pearson Correlation**: Measures linear relationship between wellbeing factors and performance.

### ML Pipeline:

```
Raw Features (20+) 
    → ColumnTransformer 
        → StandardScaler (numeric: study_hours, attendance, sleep, screen_time, physical_activity, previous_scores)
        → OneHotEncoder (categorical: gender, stress_level, exam_anxiety, class)
    → 4 Models (Linear, Ridge, Random Forest, Gradient Boosting)
    → 5-Fold Cross-Validation
    → Best Model Selection (highest CV R²)
    → Feature Importance Extraction
```

---

## Module 2: ai_guidance_agent.py (Google Gemini Integration)

### WHAT it does:
- Integrates Google Gemini 4 Hydrogen API
- Provides 6 types of personalized guidance
- Explains 14 SEM3-WI concepts with What/Why/Example/Week
- Processes uploaded files (CSV, JSON, PDF, text, images, code)
- Maintains chat history with streaming responses
- Generates comprehensive reports and student comparisons
- Falls back to rule-based responses when API unavailable

### WHY each component:

| Component | Problem Solved | SEM3-WI Concept |
|-----------|---------------|-----------------|
| `StudentContext` dataclass | Structured AI context | Week 1: dataclasses |
| `GuidanceType` enum | Type-safe guidance categories | Week 1: enums |
| `ResponseFormat` enum | Structured output formats | Week 1: enums |
| `@lru_cache` on explanations | Performance optimization | Week 1: decorators |
| `process_uploaded_file()` | Multi-format file analysis | Week 1: file I/O, mimetypes |
| `chat()` with history | Conversational interface | Week 1: classes, state |
| `generate_comprehensive_report()` | Automated reporting | Week 1: string formatting |
| `compare_students()` | Multi-student analysis | Week 1: list processing |
| Fallback responses | Resilience without API | Week 1: error handling |

### 6 Guidance Types:

1. **Performance Analysis** - Comprehensive assessment with strengths/weaknesses
2. **Study Plan** - Personalized weekly schedule (2-8 weeks)
3. **Motivation** - Encouraging, specific feedback
4. **Stress Management** - Evidence-based techniques (immediate, daily, exam-day)
5. **Subject-Specific** - Targeted guidance per subject
6. **Q&A** - Natural language questions about performance

### 14 Built-in Concept Explanations:

| Concept | Week | What | Why |
|---------|------|------|-----|
| pandas | 2 | DataFrames, groupby, merge, pivot | Core data manipulation |
| numpy | 2 | Arrays, statistics, correlations | Numerical computing foundation |
| matplotlib | 2 | Static plots, customization | Publication-quality viz |
| seaborn | 2 | Statistical visualizations | Built-in statistical plots |
| plotly | 2 | Interactive web charts | Dashboard interactivity |
| scikit-learn | 2 | ML algorithms, pipelines | Industry-standard ML |
| preprocessing | 2 | Scaling, encoding, pipelines | Data preparation for ML |
| model_evaluation | 2 | CV, metrics, comparison | Robust model selection |
| statistical_tests | 2 | Wilcoxon, ANOVA, Pearson | Evidence-based insights |
| streamlit | 2 | Web app, session state, caching | Rapid dashboard development |
| session_state | 2 | Persistent state across reruns | User interaction memory |
| caching | 1 | @st.cache_data, @st.cache_resource | Performance optimization |
| functions | 1 | Reusable code blocks | Modularity, DRY principle |
| decorators | 1 | @lru_cache, @property, @staticmethod | Cross-cutting concerns |
| error_handling | 1 | try/except, logging | Robustness |
| classes_oop | 1 | Encapsulation, dataclasses | Structured data modeling |
| file_io | 1 | CSV, JSON, joblib | Data persistence |

### Advanced Features:

- **File Processing**: CSV/JSON (structured), PDF (text extraction), Images (base64), Code files (syntax)
- **Chat History**: 20-message rolling window with metadata
- **Streaming Responses**: Real-time token streaming (when API supports)
- **Conversation Export/Import**: JSON persistence
- **Comprehensive Reports**: Executive summary + detailed analysis + recommendations
- **Student Comparison**: Multi-student analysis with rankings

---

## Module 3: dashboard_app.py (Streamlit Web Application)

### WHAT it does:
- 7-page interactive web dashboard
- Session state management for persistence
- Caching for performance
- Plotly interactive visualizations
- AI chat interface with file upload
- Team presentation mode

### WHY each page:

| Page | Purpose | Key Features |
|------|---------|--------------|
| **Overview** | Cohort-level insights | Metrics, subject comparison, distributions, wellbeing correlations, statistical tests |
| **Student Analysis** | Individual deep-dive | Subject table, radar chart, weak/strong/declining areas, recommendations, wellbeing |
| **Subject Analysis** | Per-subject trends | Distributions, box plots, study hours/attendance scatter, cross-subject radar |
| **AI Guidance** | Structured AI guidance | 6 guidance types with dedicated prompts, cached responses |
| **AI Chat** | Conversational AI | File upload, chat history, quick actions, student context |
| **Predictions** | ML predictions | Model comparison, feature importance, individual predictions |
| **Concepts** | SEM3-WI explanations | 14 concepts with What/Why/Example/Week, team guide |

### Streamlit Concepts Used:

| Concept | Usage | SEM3-WI Week |
|---------|-------|--------------|
| `st.set_page_config` | App configuration | 2 |
| `st.sidebar` | Navigation, controls | 2 |
| `st.session_state` | Persistent data across reruns | 2 |
| `@st.cache_data` | Data loading caching | 2 |
| `@st.cache_resource` | Analyzer/AI agent caching | 2 |
| `st.columns` | Responsive layouts | 2 |
| `st.tabs` / `st.expander` | Organized content | 2 |
| `st.chat_message` | ChatGPT-like interface | 2 |
| `st.file_uploader` | File upload handling | 2 |
| `st.plotly_chart` | Interactive visualizations | 2 |
| `st.metric` | KPI display | 2 |
| `st.dataframe` | Interactive tables | 2 |

---

## Data Flow

```
student_marks_dataset.csv (1000 students, 23 columns)
         │
         ▼
StudentPerformanceAnalyzer.load_data()
         │
         ├──▶ analyze_cohort() ──▶ Overview Page
         │
         ├──▶ analyze_individual(student_id) ──▶ Student Analysis Page
         │
         ├──▶ Subject filtering ──▶ Subject Analysis Page
         │
         ├──▶ train_prediction_models() ──▶ Predictions Page
         │       │
         │       └──▶ predict_improvement(student_id)
         │
         └──▶ StudentContext ──▶ AI Guidance Agent
                 │
                 ├──▶ generate_performance_analysis()
                 ├──▶ generate_study_plan()
                 ├──▶ generate_motivation()
                 ├──▶ generate_stress_guidance()
                 ├──▶ generate_subject_guidance()
                 ├──▶ answer_question()
                 ├──▶ chat() [with file upload + history]
                 ├──▶ generate_comprehensive_report()
                 └──▶ compare_students()
```

---

## Deployment Guide

### Local Development:
```bash
# 1. Clone repository
git clone https://github.com/Future-spec/Student-Analysis-Dashboard.git
cd Student-Analysis-Dashboard

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run dashboard
streamlit run dashboard_app.py
# Opens at http://localhost:8501
```

### Streamlit Cloud Deployment:
1. Push to GitHub (this repo)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect GitHub repository: `Future-spec/Student-Analysis-Dashboard`
4. Main file: `dashboard_app.py`
5. Add secret in Streamlit Cloud dashboard:
   ```
   GOOGLE_API_KEY = "your_google_gemini_api_key"
   ```
6. Deploy!

### Required Secrets:
- `GOOGLE_API_KEY` - Google Generative AI API key (get from https://aistudio.google.com)

---

## Team Presentation Breakdown (4 People, ~25 minutes)

### Person 1: Data & Analysis Engine (5-7 min)
**Module**: `student_performance_analyzer.py` (core analysis)
**Talking Points**:
- Data loading with validation (try/except, pandas)
- Cohort analysis: 1000 students, 5 subjects, wellbeing metrics
- Individual analysis: trends, percentiles, performance levels
- Statistical tests: WHY Wilcoxon (paired), WHY ANOVA (groups), WHY Pearson (correlations)
- Wellbeing correlations: sleep, screen time, stress ↔ performance
- Demo: Overview page + Student Analysis page

### Person 2: Machine Learning Pipeline (5-7 min)
**Module**: `student_performance_analyzer.py` (ML section)
**Talking Points**:
- Feature engineering: 20+ features from raw data
- Preprocessing pipeline: ColumnTransformer (StandardScaler + OneHotEncoder)
- 4 models compared: Linear, Ridge, Random Forest, Gradient Boosting
- 5-fold cross-validation for robust evaluation
- Best model: Gradient Boosting (CV R² = 0.824)
- Feature importance: Stress level (35.6%), Study hours (32.3%)
- Individual predictions with confidence intervals
- Demo: Predictions page

### Person 3: AI Integration (5-7 min)
**Module**: `ai_guidance_agent.py`
**Talking Points**:
- Google Gemini 4 Hydrogen integration
- 6 specialized system prompts for different guidance types
- StudentContext dataclass for structured prompting
- @lru_cache for concept explanations (100-entry cache)
- Fallback responses when API unavailable
- Advanced: file processing (CSV, PDF, images, code), chat history, streaming
- Comprehensive reports and student comparison
- Demo: AI Guidance page + AI Chat page

### Person 4: Dashboard & Visualization (5-7 min)
**Module**: `dashboard_app.py`
**Talking Points**:
- Streamlit architecture: 7 pages, sidebar navigation
- Session state for persistence (analyzer, AI agent, selections, chat)
- Caching: @st.cache_data (data), @st.cache_resource (analyzer, AI)
- Plotly for interactive charts (hover, zoom, filter)
- AI Chat: file upload, conversation history, quick actions
- Concept explanations page with team guide
- Deployment: Streamlit Cloud with secrets
- Demo: Full dashboard walkthrough

---

## Key Questions Answered

### WHAT does each module do?
- **student_performance_analyzer.py**: All data analysis, statistics, ML
- **ai_guidance_agent.py**: All AI interactions, explanations, chat
- **dashboard_app.py**: All UI, visualization, user interaction

### WHY were these concepts/modules chosen?
- **pandas/numpy**: Industry standard for data manipulation
- **scikit-learn**: Production-ready ML with consistent API
- **Plotly**: Interactive web visualizations (not static)
- **Streamlit**: Rapid data app development (Python-only)
- **Google Gemini**: State-of-the-art LLM for educational guidance
- **Statistical tests**: Evidence-based insights, not just descriptive
- **Dataclasses**: Type-safe, self-documenting data structures
- **Decorators**: Cross-cutting concerns (caching, logging)

### HOW do they integrate?
- Analyzer → provides StudentContext → AI Agent
- Analyzer → provides ML predictions → Dashboard
- Dashboard → manages session state → coordinates all modules
- AI Agent → caches explanations → Concepts page

---

## File Structure

```
SEM3-WI-Student-Analysis-Dashboard/
├── dashboard_app.py                 # Main Streamlit app (7 pages)
├── student_performance_analyzer.py  # Core analysis engine
├── ai_guidance_agent.py             # Google Gemini AI integration
├── requirements.txt                 # Python dependencies
├── EXPLANATION.md                   # This file
├── README.md                        # Project overview
├── .streamlit/
│   └── config.toml                 # Streamlit configuration
├── files_extracted/
│   ├── student_marks_dataset.csv   # 1000 students, 23 columns
│   └── student_marks_analysis.ipynb
└── .gitignore
```

---

## Requirements

```
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=5.15.0
scikit-learn>=1.3.0
scipy>=1.11.0
matplotlib>=3.7.0
seaborn>=0.12.0
google-generativeai>=0.3.0
joblib>=1.3.0
PyPDF2>=3.0.0
Pillow>=10.0.0
```

---

## Sample Dataset Description

**student_marks_dataset.csv**: 1000 synthetic but realistic student records

| Category | Columns |
|----------|---------|
| Demographics | Student_ID, Class, Gender |
| Wellbeing | Study_Hours_Per_Day, Attendance_Percent, Sleep_Hours, Screen_Time_Hrs_Per_Day, Physical_Activity_Hrs_Per_Week, Stress_Level, Exam_Anxiety |
| Subjects (Previous) | Maths_Previous, Science_Previous, English_Previous, Hindi_Previous, Social_Science_Previous |
| Subjects (Current) | Maths_Current, Science_Current, English_Current, Hindi_Current, Social_Science_Current |

---

## License

MIT License - Educational use encouraged.

---

## Acknowledgments

- SEM3-WI Course Instructors for the 2-week curriculum
- Google Gemini API for AI capabilities
- Streamlit Team for the amazing framework
- scikit-learn, pandas, numpy, Plotly communities