# 🎓 Student Performance Analysis Dashboard

[![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive **student performance analysis system** that analyzes exam/practical marks, provides AI-powered personalized guidance, predicts future performance, and explains all concepts used — built for the SEM3-WI 2-week session.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📊 **Cohort Analysis** | Overall statistics, subject comparisons, wellbeing impact |
| 👤 **Individual Analysis** | Per-student deep-dive with weak/strong areas & trends |
| 📚 **Subject Analysis** | Distribution plots, scatter analysis, cross-subject radar |
| 🤖 **AI Guidance** | 6 guidance types via Google Gemini (Performance, Study Plan, Motivation, Stress, Subject, Q&A) |
| 💬 **AI Chat** | ChatGPT-like interface with file upload, conversation history, streaming |
| 🔮 **ML Predictions** | 4-model comparison, feature importance, individual predictions |
| 📚 **Concept Explanations** | 14 SEM3-WI concepts with What/Why/Example for team presentation |

## 🚀 Quick Start

### Local Development
```bash
# Clone & setup
git clone https://github.com/Future-spec/Student-Analysis-Dashboard.git
cd Student-Analysis-Dashboard

# Virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard_app.py
```

### Streamlit Cloud Deployment
1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Main file: `dashboard_app.py`
5. Add secret: `GOOGLE_API_KEY = "your-gemini-api-key"`
6. Deploy!

## 📁 Project Structure

```
├── dashboard_app.py              # Main Streamlit application (7 pages)
├── student_performance_analyzer.py  # Core analysis engine
├── ai_guidance_agent.py          # Google Gemini AI integration
├── requirements.txt              # Python dependencies
├── EXPLANATION.md                # Complete project explanation
├── README.md                     # This file
├── .streamlit/
│   └── config.toml              # Streamlit configuration
├── files_extracted/
│   ├── student_marks_dataset.csv # Sample dataset (1000 students)
│   └── student_marks_analysis.ipynb
└── .gitignore
```

## 📊 Dashboard Pages

### 1. Overview
- Cohort-level metrics (1000 students)
- Subject performance comparison (Previous vs Current)
- Performance distribution pie chart
- Wellbeing impact (Stress, Attendance correlations)
- Statistical test results (Wilcoxon, ANOVA)

### 2. Student Analysis
- Individual student selector
- Subject-wise scores with trends
- Weak/Strong/Declining subject identification
- Priority-coded personalized recommendations
- Wellbeing profile

### 3. Subject Analysis
- Per-subject score distributions
- Study hours vs Performance scatter
- Attendance vs Performance scatter
- Cross-subject radar chart

### 4. AI Guidance
- **Performance Analysis**: Comprehensive assessment
- **Study Plan**: 2-8 week personalized schedule
- **Motivation**: Encouraging, specific feedback
- **Stress Management**: Evidence-based techniques
- **Subject-Specific**: Targeted guidance per subject
- **Q&A**: Ask anything about performance

### 5. AI Chat (Advanced)
- ChatGPT-like conversational interface
- File upload (CSV, JSON, PDF, images, code)
- Conversation history with metadata
- Quick action buttons
- Student context integration

### 6. Predictions
- Model comparison (Linear, Ridge, RF, Gradient Boosting)
- Feature importance visualization
- Individual improvement prediction

### 7. Concepts
- 14 SEM3-WI concepts explained (What/Why/Example)
- Searchable, categorized by topic
- Team presentation guide (4 people)

## 🧠 SEM3-WI Concepts Covered

### Week 1: Python Fundamentals
- Functions, Decorators (`@lru_cache`, `@st.cache`)
- Error Handling (`try/except`)
- Classes & OOP (Dataclasses)
- File I/O (CSV, JSON, joblib)
- Data Cleaning

### Week 2: Data Science & ML
- **pandas**: DataFrames, groupby, merge, pivot
- **numpy**: Arrays, statistics, correlations
- **matplotlib/seaborn/plotly**: Visualizations
- **scikit-learn**: Pipelines, preprocessing, models, CV
- **Statistical Tests**: Wilcoxon, ANOVA, Pearson
- **Streamlit**: Web app, session state, caching

## 👥 Team Presentation (4 People)

| Person | Focus | Module | Time |
|--------|-------|--------|------|
| 1 | Data & Analysis | `student_performance_analyzer.py` | 5-7 min |
| 2 | Machine Learning | `student_performance_analyzer.py` (ML) | 5-7 min |
| 3 | AI Integration | `ai_guidance_agent.py` | 5-7 min |
| 4 | Dashboard & Viz | `dashboard_app.py` | 5-7 min |

See [EXPLANATION.md](EXPLANATION.md) for detailed talking points.

## 🔧 Configuration

### Environment Variables
Create `.env` file:
```env
GOOGLE_API_KEY=your_google_api_key_here
```

### Streamlit Config (`.streamlit/config.toml`)
```toml
[server]
port = 8501
headless = true

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
```

## 📈 Sample Dataset

The included `student_marks_dataset.csv` contains:
- **1000 students** with synthetic but realistic data
- **23 columns**: Demographics, wellbeing, 10 subjects (Previous/Current)
- **Subjects**: Maths, Science, English, Hindi, Social Science
- **Wellbeing**: Study hours, attendance, sleep, screen time, physical activity, stress, anxiety

## 🤖 AI Agent Details

- **Model**: Google Gemini 4 Hydrogen
- **Library**: `google-generativeai`
- **Caching**: `@lru_cache` (100 responses)
- **Fallback**: Rule-based responses when API unavailable
- **Prompt Types**: 6 specialized system prompts
- **Advanced**: File processing, chat history, streaming, comprehensive reports, student comparison

## 🔮 ML Pipeline

```
Features (20+) → Preprocessing → 4 Models → 5-Fold CV → Best Model → Prediction
                (StandardScaler + OneHotEncoder)
```

**Models Compared**:
1. Linear Regression
2. Ridge Regression (α=1.0)
3. Random Forest (100 estimators)
4. Gradient Boosting (100 estimators)

**Metrics**: R², MAE, RMSE (cross-validated)

**Best Model**: Gradient Boosting (CV R² = 0.824)

**Top Features**: Stress Level (35.6%), Study Hours (32.3%), Attendance (14.3%)

## 📝 License

MIT License - Feel free to use for educational purposes.

## 🙏 Acknowledgments

- SEM3-WI Course Instructors
- Google Gemini API
- Streamlit Team
- scikit-learn, pandas, numpy communities

---

**Built for SEM3-WI 2-Week Session** | Demonstrates end-to-end data science + AI + deployment