"""
AI Guidance Agent - Google Gemini Integration
==============================================

This module integrates Google's Gemini AI to provide:
- Personalized student guidance and explanations
- Concept explanations for educational modules
- Natural language responses to student queries
- Automated report generation with AI insights

WHY this module exists:
- Provides intelligent, contextual guidance beyond rule-based recommendations
- Explains WHY certain concepts/modules are used in analysis
- Generates human-readable explanations for students and educators
- Supports the "what and why" requirement for 2-week SEM3-WI concepts

CONCEPTS USED:
- API integration with Google Generative AI
- Prompt engineering for educational context
- Response parsing and validation
- Caching for performance
- Error handling and fallbacks
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
import hashlib
from functools import lru_cache

# Google Generative AI
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    genai = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GuidanceType(Enum):
    """Types of guidance the AI can provide"""
    PERFORMANCE_ANALYSIS = "performance_analysis"
    STUDY_PLAN = "study_plan"
    CONCEPT_EXPLANATION = "concept_explanation"
    MOTIVATION = "motivation"
    CAREER_GUIDANCE = "career_guidance"
    STRESS_MANAGEMENT = "stress_management"
    SUBJECT_SPECIFIC = "subject_specific"


class ResponseFormat(Enum):
    """Format of AI response"""
    STRUCTURED = "structured"  # JSON with specific fields
    CONVERSATIONAL = "conversational"  # Natural language
    BULLET_POINTS = "bullet_points"  # List format
    DETAILED_REPORT = "detailed_report"  # Comprehensive report


@dataclass
class AIResponse:
    """Structured AI response"""
    content: str
    guidance_type: GuidanceType
    format: ResponseFormat
    confidence: float
    metadata: Dict[str, Any]
    tokens_used: Optional[int] = None
    model: str = "gemini-4-hydrogen"


@dataclass
class StudentContext:
    """Context for AI guidance generation"""
    student_id: str
    name: Optional[str] = None
    class_level: int = 10
    subjects: List[Dict] = None
    overall_performance: float = 0.0
    weak_subjects: List[str] = None
    strong_subjects: List[str] = None
    study_hours: float = 0
    attendance: float = 0
    stress_level: str = "Medium"
    exam_anxiety: str = "No"
    goals: List[str] = None
    learning_style: str = "visual"
    
    def __post_init__(self):
        if self.subjects is None:
            self.subjects = []
        if self.weak_subjects is None:
            self.weak_subjects = []
        if self.strong_subjects is None:
            self.strong_subjects = []
        if self.goals is None:
            self.goals = []


class AIGuidanceAgent:
    """
    AI Agent for generating personalized student guidance using Google Gemini.
    
    WHY this class:
    - Centralizes all AI interactions
    - Manages prompts, context, and responses
    - Provides caching for repeated queries
    - Handles errors gracefully with fallbacks
    - Supports multiple guidance types
    
    CONCEPTS FROM SEM3-WI:
    - API integration (Week 2: External libraries)
    - Error handling with try/except (Week 1: Exception handling)
    - Caching with functools.lru_cache (Week 1: Functions, decorators)
    - Data classes for structured data (Week 1: Classes, dataclasses)
    - JSON serialization (Week 1: File I/O, JSON)
    - Logging (Week 2: Debugging, monitoring)
    """
    
    # System prompts for different guidance types
    SYSTEM_PROMPTS = {
        GuidanceType.PERFORMANCE_ANALYSIS: """You are an expert educational analyst. Analyze student performance data and provide:
1. Clear assessment of current performance
2. Specific strengths and weaknesses
3. Actionable improvement strategies
4. Encouraging but honest feedback
Use educational psychology principles. Be specific, not generic.""",
        
        GuidanceType.STUDY_PLAN: """You are a study planning expert. Create personalized study plans that:
1. Account for current schedule and habits
2. Prioritize weak subjects without neglecting strong ones
3. Include breaks, sleep, and physical activity
4. Use evidence-based techniques (spaced repetition, active recall, Pomodoro)
5. Are realistic and sustainable""",
        
        GuidanceType.CONCEPT_EXPLANATION: """You are a computer science educator explaining SEM3-WI concepts. For each concept:
1. Explain WHAT it is in simple terms
2. Explain WHY it's used in this project
3. Give a practical example from the student analysis context
4. Connect to real-world applications
Target audience: Students who completed 2-week Python/data science bootcamp""",
        
        GuidanceType.MOTIVATION: """You are a supportive academic mentor. Provide motivation that:
1. Acknowledges effort and progress
2. Reframes challenges as growth opportunities
3. Gives specific, achievable next steps
2. Avoids toxic positivity
3. Builds self-efficacy""",
        
        GuidanceType.STRESS_MANAGEMENT: """You are a student wellness advisor. Provide stress management advice that:
1. Is evidence-based (CBT, mindfulness, time management)
2. Is practical for student schedules
3. Addresses exam anxiety specifically
4. Encourages professional help when needed
5. Normalizes stress as part of learning""",
        
        GuidanceType.SUBJECT_SPECIFIC: """You are a subject matter expert. Provide subject-specific guidance that:
1. Identifies key concepts the student is missing
2. Suggests specific resources and practice methods
3. Connects topics to exam patterns
4. Gives concrete study techniques for that subject""",
        
        GuidanceType.CAREER_GUIDANCE: """You are a career counselor for students. Provide guidance that:
1. Connects current subjects to career paths
2. Suggests skill development beyond curriculum
3. Mentions relevant certifications/projects
4. Is realistic about academic requirements"""
    }
    
    # Concept explanations for SEM3-WI modules
    CONCEPT_EXPLANATIONS = {
        "pandas": {
            "what": "pandas is a powerful data manipulation library providing DataFrame and Series objects for structured data analysis",
            "why": "Used for loading CSV data, cleaning missing values, grouping student data, computing statistics, and preparing features for ML models",
            "example": "df.groupby('Stress Level')['Overall_Average'].mean() computes average performance by stress level",
            "week": 2,
            "key_methods": ["read_csv", "groupby", "fillna", "merge", "pivot_table", "apply"]
        },
        "numpy": {
            "what": "NumPy provides n-dimensional arrays and mathematical functions for numerical computing",
            "why": "Used for statistical calculations, matrix operations in ML, correlation matrices, and efficient array computations",
            "example": "np.mean(scores), np.corrcoef(x, y), np.percentile(data, 75)",
            "week": 2,
            "key_methods": ["array", "mean", "std", "corrcoef", "percentile", "random"]
        },
        "matplotlib": {
            "what": "Matplotlib is a comprehensive plotting library for creating static, animated, and interactive visualizations",
            "why": "Used for performance trend charts, subject comparison graphs, correlation heatmaps, and distribution plots",
            "example": "plt.plot(subjects, scores), plt.bar(categories, values), plt.heatmap(corr_matrix)",
            "week": 2,
            "key_methods": ["plot", "bar", "hist", "scatter", "heatmap", "subplots"]
        },
        "seaborn": {
            "what": "Seaborn is a statistical visualization library built on matplotlib with attractive defaults",
            "why": "Used for pair plots, violin plots, box plots, and regression plots showing relationships between variables",
            "example": "sns.pairplot(df), sns.boxplot(x='Stress Level', y='Performance'), sns.regplot()",
            "week": 2,
            "key_methods": ["pairplot", "boxplot", "violinplot", "regplot", "heatmap", "distplot"]
        },
        "scikit-learn": {
            "what": "Scikit-learn provides machine learning algorithms for classification, regression, clustering, and preprocessing",
            "why": "Used for building prediction models (Random Forest, Linear Regression), preprocessing pipelines, cross-validation, and model evaluation",
            "example": "Pipeline([('scaler', StandardScaler()), ('model', RandomForestRegressor())]), cross_val_score()",
            "week": 2,
            "key_methods": ["train_test_split", "Pipeline", "ColumnTransformer", "cross_val_score", "GridSearchCV"]
        },
        "preprocessing": {
            "what": "Data preprocessing transforms raw data into format suitable for ML models",
            "why": "StandardScaler normalizes features, OneHotEncoder handles categorical variables, LabelEncoder encodes target labels",
            "example": "ColumnTransformer([('num', StandardScaler(), num_cols), ('cat', OneHotEncoder(), cat_cols)])",
            "week": 2,
            "key_methods": ["StandardScaler", "OneHotEncoder", "LabelEncoder", "MinMaxScaler", "RobustScaler"]
        },
        "model_evaluation": {
            "what": "Model evaluation assesses ML model performance using metrics and validation techniques",
            "why": "R² score, MAE, RMSE measure prediction accuracy; cross-validation ensures generalization; prevents overfitting",
            "example": "r2_score(y_true, y_pred), mean_absolute_error(), cross_val_score(model, X, y, cv=5)",
            "week": 2,
            "key_methods": ["r2_score", "mean_absolute_error", "mean_squared_error", "cross_val_score", "classification_report"]
        },
        "statistical_tests": {
            "what": "Statistical tests determine if observed differences are significant or due to chance",
            "why": "Wilcoxon signed-rank test compares before/after scores; ANOVA tests group differences; correlation tests relationships",
            "example": "wilcoxon(before, after), f_oneway(group1, group2, group3), pearsonr(x, y)",
            "week": 2,
            "key_methods": ["wilcoxon", "ttest_rel", "f_oneway", "pearsonr", "spearmanr", "chi2_contingency"]
        },
        "sqlite": {
            "what": "SQLite is a lightweight, file-based relational database engine",
            "why": "Used for persistent storage of student records, analysis results, and historical tracking without server setup",
            "example": "CREATE TABLE students (id, name, marks); INSERT INTO students VALUES (1, 'John', 85); SELECT * FROM students WHERE marks > 80",
            "week": 2,
            "key_methods": ["connect", "execute", "fetchall", "commit", "cursor", "pandas.read_sql"]
        },
        "file_io": {
            "what": "File I/O operations read from and write to various file formats",
            "why": "CSV for data exchange, JSON for configuration/reports, pickle/joblib for model persistence, Excel for reports",
            "example": "pd.read_csv('data.csv'), df.to_json('report.json'), joblib.dump(model, 'model.pkl')",
            "week": 1,
            "key_methods": ["open", "read", "write", "json.load", "json.dump", "pickle.dump", "joblib.dump"]
        },
        "data_cleaning": {
            "what": "Data cleaning handles missing values, outliers, inconsistencies, and validation",
            "why": "Ensures data quality before analysis: fillna for missing marks, range validation for percentages, outlier detection",
            "example": "df.fillna(df.median()), df[(df['marks'] >= 0) & (df['marks'] <= 100)], df.drop_duplicates()",
            "week": 1,
            "key_methods": ["fillna", "dropna", "drop_duplicates", "astype", "clip", "replace"]
        },
        "functions": {
            "what": "Functions are reusable blocks of code that perform specific tasks",
            "why": "Modularizes analysis: analyze_student(), compute_statistics(), generate_report() - enables testing and reuse",
            "example": "def analyze_performance(student_id): ... return results",
            "week": 1,
            "key_methods": ["def", "return", "parameters", "docstrings", "type hints", "decorators"]
        },
        "classes_oop": {
            "what": "Object-oriented programming organizes code into classes with attributes and methods",
            "why": "StudentProfile, SubjectPerformance, Analyzer classes encapsulate data and behavior for maintainability",
            "example": "class StudentProfile: def __init__(self, id, marks): self.id = id; self.marks = marks",
            "week": 1,
            "key_methods": ["class", "__init__", "self", "methods", "properties", "dataclass", "inheritance"]
        },
        "error_handling": {
            "what": "Error handling manages exceptions gracefully using try/except/finally blocks",
            "why": "Handles missing files, invalid data, API failures, division by zero - prevents crashes and provides meaningful feedback",
            "example": "try: df = pd.read_csv(file) except FileNotFoundError: logger.error('File not found'); return default_data",
            "week": 1,
            "key_methods": ["try", "except", "finally", "raise", "Exception", "logging", "custom exceptions"]
        },
        "decorators": {
            "what": "Decorators modify function behavior without changing their code",
            "why": "@lru_cache caches AI responses, @property creates computed attributes, @staticmethod for utility functions",
            "example": "@lru_cache(maxsize=100) def get_guidance(student_id): ...",
            "week": 1,
            "key_methods": ["@decorator", "functools.wraps", "lru_cache", "property", "staticmethod", "classmethod"]
        },
        "streamlit": {
            "what": "Streamlit creates interactive web apps for data science with minimal code",
            "why": "Dashboard for visualizing student performance, interactive filters, real-time predictions, and AI guidance display",
            "example": "st.title('Dashboard'), st.selectbox('Student', ids), st.plotly_chart(fig), st.button('Analyze')",
            "week": 2,
            "key_methods": ["title", "selectbox", "slider", "plotly_chart", "dataframe", "button", "columns", "tabs"]
        }
    }
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gemini-4-hydrogen"):
        """
        Initialize the AI Guidance Agent.
        
        Args:
            api_key: Google Generative AI API key
            model_name: Model to use (default: gemini-4-hydrogen)
        """
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')
        self.model_name = model_name
        self.model = None
        self.cache = {}
        self.request_count = 0
        self.error_count = 0
        
        if GENAI_AVAILABLE and self.api_key:
            self._initialize_model()
        else:
            logger.warning("Google Generative AI not available or API key not set. Using fallback responses.")
    
    def _initialize_model(self):
        """Initialize the Gemini model"""
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
            logger.info(f"Initialized Gemini model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini model: {e}")
            self.model = None
    
    def _get_cache_key(self, prompt: str, context: Dict) -> str:
        """Generate cache key for prompt + context"""
        content = f"{prompt}{json.dumps(context, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _call_gemini(self, prompt: str, system_prompt: str = "", 
                     temperature: float = 0.7, max_tokens: int = 2048) -> AIResponse:
        """Call Gemini API with error handling"""
        if not self.model:
            return self._fallback_response(prompt, system_prompt)
        
        cache_key = self._get_cache_key(prompt, {"system": system_prompt, "temp": temperature})
        if cache_key in self.cache:
            logger.info("Returning cached response")
            cached = self.cache[cache_key]
            cached.metadata['cached'] = True
            return cached
        
        try:
            full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            
            response = self.model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                )
            )
            
            self.request_count += 1
            
            ai_response = AIResponse(
                content=response.text,
                guidance_type=GuidanceType.PERFORMANCE_ANALYSIS,  # Will be overridden
                format=ResponseFormat.CONVERSATIONAL,
                confidence=0.9,
                metadata={'model': self.model_name, 'request_num': self.request_count},
                tokens_used=getattr(response.usage_metadata, 'total_token_count', None) if hasattr(response, 'usage_metadata') else None,
                model=self.model_name
            )
            
            # Cache the response
            self.cache[cache_key] = ai_response
            
            return ai_response
            
        except Exception as e:
            self.error_count += 1
            logger.error(f"Gemini API error: {e}")
            return self._fallback_response(prompt, system_prompt)
    
    def _fallback_response(self, prompt: str, system_prompt: str) -> AIResponse:
        """Provide fallback response when AI is unavailable"""
        fallback_content = (
            "AI guidance is currently unavailable. Here's a structured analysis based on your data:\n\n"
            "1. **Performance Review**: Check your subject-wise scores and identify areas below 60%\n"
            "2. **Study Plan**: Allocate 2+ hours daily, prioritize weak subjects\n"
            "3. **Wellbeing**: Ensure 7-8 hours sleep, regular exercise, manage screen time\n"
            "4. **Next Steps**: Meet with teachers for weak subjects, practice past papers\n\n"
            "For personalized AI guidance, please ensure the Google API key is configured."
        )
        
        return AIResponse(
            content=fallback_content,
            guidance_type=GuidanceType.PERFORMANCE_ANALYSIS,
            format=ResponseFormat.STRUCTURED,
            confidence=0.3,
            metadata={'fallback': True, 'error_count': self.error_count},
            model="fallback"
        )
    
    def generate_performance_analysis(self, context: StudentContext) -> AIResponse:
        """Generate detailed performance analysis"""
        prompt = self._build_performance_prompt(context)
        system_prompt = self.SYSTEM_PROMPTS[GuidanceType.PERFORMANCE_ANALYSIS]
        
        response = self._call_gemini(prompt, system_prompt, temperature=0.5)
        response.guidance_type = GuidanceType.PERFORMANCE_ANALYSIS
        response.format = ResponseFormat.DETAILED_REPORT
        return response
    
    def generate_study_plan(self, context: StudentContext, weeks: int = 4) -> AIResponse:
        """Generate personalized study plan"""
        prompt = self._build_study_plan_prompt(context, weeks)
        system_prompt = self.SYSTEM_PROMPTS[GuidanceType.STUDY_PLAN]
        
        response = self._call_gemini(prompt, system_prompt, temperature=0.6)
        response.guidance_type = GuidanceType.STUDY_PLAN
        response.format = ResponseFormat.STRUCTURED
        return response
    
    def explain_concept(self, concept: str, context: Optional[str] = None) -> AIResponse:
        """Explain a SEM3-WI concept with what/why/example"""
        # First check built-in explanations
        if concept.lower() in self.CONCEPT_EXPLANATIONS:
            builtin = self.CONCEPT_EXPLANATIONS[concept.lower()]
            content = self._format_concept_explanation(concept, builtin, context)
            return AIResponse(
                content=content,
                guidance_type=GuidanceType.CONCEPT_EXPLANATION,
                format=ResponseFormat.STRUCTURED,
                confidence=1.0,
                metadata={'source': 'builtin', 'concept': concept},
                model="builtin"
            )
        
        # Otherwise use AI
        prompt = f"Explain the concept '{concept}' as used in a student performance analysis project. "
        if context:
            prompt += f"Context: {context}. "
        prompt += "Include: 1) What it is, 2) Why it's used here, 3) Practical example, 4) Key methods/functions."
        
        system_prompt = self.SYSTEM_PROMPTS[GuidanceType.CONCEPT_EXPLANATION]
        response = self._call_gemini(prompt, system_prompt, temperature=0.4)
        response.guidance_type = GuidanceType.CONCEPT_EXPLANATION
        response.format = ResponseFormat.STRUCTURED
        return response
    
    def explain_all_concepts(self) -> Dict[str, AIResponse]:
        """Explain all SEM3-WI concepts used in the project"""
        explanations = {}
        for concept, details in self.CONCEPT_EXPLANATIONS.items():
            explanations[concept] = self.explain_concept(concept)
        return explanations
    
    def generate_motivation(self, context: StudentContext) -> AIResponse:
        """Generate motivational message"""
        prompt = self._build_motivation_prompt(context)
        system_prompt = self.SYSTEM_PROMPTS[GuidanceType.MOTIVATION]
        
        response = self._call_gemini(prompt, system_prompt, temperature=0.8)
        response.guidance_type = GuidanceType.MOTIVATION
        response.format = ResponseFormat.CONVERSATIONAL
        return response
    
    def generate_stress_guidance(self, context: StudentContext) -> AIResponse:
        """Generate stress management guidance"""
        prompt = self._build_stress_prompt(context)
        system_prompt = self.SYSTEM_PROMPTS[GuidanceType.STRESS_MANAGEMENT]
        
        response = self._call_gemini(prompt, system_prompt, temperature=0.6)
        response.guidance_type = GuidanceType.STRESS_MANAGEMENT
        response.format = ResponseFormat.BULLET_POINTS
        return response
    
    def generate_subject_guidance(self, context: StudentContext, subject: str) -> AIResponse:
        """Generate subject-specific guidance"""
        prompt = self._build_subject_prompt(context, subject)
        system_prompt = self.SYSTEM_PROMPTS[GuidanceType.SUBJECT_SPECIFIC]
        
        response = self._call_gemini(prompt, system_prompt, temperature=0.5)
        response.guidance_type = GuidanceType.SUBJECT_SPECIFIC
        response.format = ResponseFormat.STRUCTURED
        return response
    
    def answer_question(self, question: str, context: StudentContext) -> AIResponse:
        """Answer a general question from student"""
        prompt = f"Student Question: {question}\n\nStudent Context: {self._context_to_string(context)}"
        system_prompt = "You are a helpful academic advisor. Answer the student's question based on their context. Be encouraging and specific."
        
        response = self._call_gemini(prompt, system_prompt, temperature=0.7)
        response.guidance_type = GuidanceType.PERFORMANCE_ANALYSIS
        response.format = ResponseFormat.CONVERSATIONAL
        return response
    
    def _build_performance_prompt(self, context: StudentContext) -> str:
        """Build prompt for performance analysis"""
        subjects_str = "\n".join([
            f"- {s['subject']}: Previous={s.get('previous', 'N/A')}, Current={s.get('current', 'N/A')}, "
            f"Change={s.get('change', 'N/A')}%, Level={s.get('level', 'N/A')}"
            for s in context.subjects
        ])
        
        return f"""
Student Profile:
- ID: {context.student_id}
- Class: {context.class_level}
- Overall Average: {context.overall_performance:.1f}%
- Study Hours/Day: {context.study_hours}
- Attendance: {context.attendance}%
- Sleep Hours: {context.sleep_hours}
- Screen Time: {context.screen_time} hrs/day
- Physical Activity: {context.physical_activity} hrs/week
- Stress Level: {context.stress_level}
- Exam Anxiety: {context.exam_anxiety}

Subject Performance:
{subjects_str}

Weak Subjects: {', '.join(context.weak_subjects) if context.weak_subjects else 'None'}
Strong Subjects: {', '.join(context.strong_subjects) if context.strong_subjects else 'None'}

Provide a comprehensive performance analysis with:
1. Overall assessment (2-3 sentences)
2. Top 3 strengths
3. Top 3 areas for improvement
4. Specific action items for each weak subject
5. Wellbeing recommendations
6. Encouraging closing statement
"""
    
    def _build_study_plan_prompt(self, context: StudentContext, weeks: int) -> str:
        """Build prompt for study plan"""
        return f"""
Create a {weeks}-week personalized study plan for:
- Student: {context.student_id}, Class {context.class_level}
- Current study hours: {context.study_hours}/day
- Weak subjects: {', '.join(context.weak_subjects)}
- Strong subjects: {', '.join(context.strong_subjects)}
- Stress level: {context.stress_level}
- Exam anxiety: {context.exam_anxiety}
- Learning style: {context.learning_style}
- Goals: {', '.join(context.goals) if context.goals else 'Improve overall performance'}

Requirements:
1. Weekly schedule with specific hours per subject
2. Include breaks, sleep (7-8 hrs), exercise (30 min/day)
3. Use Pomodoro technique (25 min focus, 5 min break)
4. Spaced repetition for weak subjects
5. Active recall practice (self-testing)
6. Weekend review sessions
7. Progress tracking milestones
8. Stress management integration

Format as structured weekly plan.
"""
    
    def _build_motivation_prompt(self, context: StudentContext) -> str:
        """Build prompt for motivation"""
        return f"""
Write an encouraging message for student {context.student_id}:
- Current average: {context.overall_performance:.1f}%
- Improved in: {', '.join(context.strong_subjects) if context.strong_subjects else 'working on all subjects'}
- Challenges: {', '.join(context.weak_subjects) if context.weak_subjects else 'maintaining consistency'}
- Stress level: {context.stress_level}

Tone: Supportive, specific, growth-oriented. Avoid generic platitudes.
Reference their actual progress and give 2-3 concrete next steps.
"""
    
    def _build_stress_prompt(self, context: StudentContext) -> str:
        """Build prompt for stress guidance"""
        return f"""
Provide stress management advice for student with:
- Stress level: {context.stress_level}
- Exam anxiety: {context.exam_anxiety}
- Sleep: {context.sleep_hours} hrs/night
- Study hours: {context.study_hours}/day
- Screen time: {context.screen_time} hrs/day
- Physical activity: {context.physical_activity} hrs/week

Give 5-7 specific, actionable techniques suitable for a student schedule.
Include: immediate relief techniques, daily habits, exam-day strategies.
"""
    
    def _build_subject_prompt(self, context: StudentContext, subject: str) -> str:
        """Build prompt for subject-specific guidance"""
        subj_data = next((s for s in context.subjects if s['subject'] == subject), {})
        
        return f"""
Provide specific guidance for {subject}:
- Current score: {subj_data.get('current', 'N/A')}%
- Previous score: {subj_data.get('previous', 'N/A')}%
- Change: {subj_data.get('change', 'N/A')}%
- Performance level: {subj_data.get('level', 'N/A')}

Include:
1. Key topics likely needing review
2. Specific study techniques for this subject
3. Practice resources/types of questions
4. Connection to other subjects
5. Exam preparation strategy
"""
    
    def _context_to_string(self, context: StudentContext) -> str:
        """Convert context to string for prompts"""
        return f"""
Student: {context.student_id}, Class {context.class_level}
Performance: {context.overall_performance:.1f}% avg
Subjects: {', '.join([s['subject'] for s in context.subjects])}
Weak: {', '.join(context.weak_subjects)}
Strong: {', '.join(context.strong_subjects)}
Habits: Study={context.study_hours}h, Sleep={context.sleep_hours}h, Screen={context.screen_time}h, Exercise={context.physical_activity}h/wk
Wellbeing: Stress={context.stress_level}, Anxiety={context.exam_anxiety}
"""
    
    def _format_concept_explanation(self, concept: str, builtin: Dict, context: Optional[str]) -> str:
        """Format built-in concept explanation"""
        lines = [
            f"# {concept.upper()} - SEM3-WI Concept Explanation",
            "",
            f"## WHAT is {concept}?",
            builtin['what'],
            "",
            f"## WHY is it used in this project?",
            builtin['why'],
            "",
            f"## PRACTICAL EXAMPLE from Student Analysis",
            builtin['example'],
            "",
            f"## KEY METHODS/FUNCTIONS",
            ", ".join(builtin['key_methods']),
            "",
            f"## WEEK COVERED: Week {builtin['week']} of SEM3-WI",
        ]
        
        if context:
            lines.extend(["", f"## CONTEXTUAL NOTE", context])
        
        return "\n".join(lines)
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get API usage statistics"""
        return {
            'total_requests': self.request_count,
            'errors': self.error_count,
            'cache_size': len(self.cache),
            'model': self.model_name,
            'available': GENAI_AVAILABLE and self.model is not None
        }
    
    def clear_cache(self):
        """Clear response cache"""
        self.cache.clear()
        logger.info("Cache cleared")


# Convenience functions
def create_ai_agent(api_key: Optional[str] = None) -> AIGuidanceAgent:
    """Factory function to create AI agent"""
    return AIGuidanceAgent(api_key=api_key)


def quick_concept_explanation(concept: str) -> str:
    """Quick concept explanation without full agent"""
    agent = AIGuidanceAgent()
    response = agent.explain_concept(concept)
    return response.content


# Example usage and testing
if __name__ == "__main__":
    # Test with sample context
    sample_context = StudentContext(
        student_id="STU001",
        class_level=10,
        subjects=[
            {"subject": "Maths", "previous": 65, "current": 72, "change": 10.8, "level": "Average"},
            {"subject": "Science", "previous": 58, "current": 55, "change": -5.2, "level": "Below Average"},
            {"subject": "English", "previous": 78, "current": 82, "change": 5.1, "level": "Good"},
        ],
        overall_performance=69.7,
        weak_subjects=["Science"],
        strong_subjects=["English"],
        study_hours=2.5,
        attendance=82,
        sleep_hours=6.5,
        screen_time=5,
        physical_activity=2,
        stress_level="Medium",
        exam_anxiety="Yes"
    )
    
    # Test concept explanations
    agent = AIGuidanceAgent()
    print("=== Concept Explanations ===")
    for concept in ["pandas", "numpy", "scikit-learn", "streamlit"]:
        resp = agent.explain_concept(concept)
        print(f"\n{resp.content[:500]}...")
    
    print("\n=== Usage Stats ===")
    print(agent.get_usage_stats())