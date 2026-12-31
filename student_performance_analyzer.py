"""
Student Performance Analyzer - Core Analysis Engine
====================================================

This module provides comprehensive analysis of student performance based on 
exam marks and practical scores. It includes:
- Performance analysis across subjects
- Trend analysis (improvement/decline)
- Weak area identification
- Personalized guidance generation
- Statistical insights

Concepts Used:
- pandas: Data manipulation and analysis
- numpy: Numerical computations
- scipy.stats: Statistical tests for significance
- sklearn: Machine learning for predictions
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from enum import Enum
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Statistical analysis
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, shapiro, normaltest

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


class PerformanceLevel(Enum):
    """Performance level categories"""
    EXCELLENT = "Excellent (≥90%)"
    GOOD = "Good (75-89%)"
    AVERAGE = "Average (60-74%)"
    BELOW_AVERAGE = "Below Average (40-59%)"
    POOR = "Poor (<40%)"


class TrendDirection(Enum):
    """Trend direction for performance changes"""
    SIGNIFICANT_IMPROVEMENT = "Significant Improvement"
    IMPROVEMENT = "Improvement"
    STABLE = "Stable"
    DECLINE = "Decline"
    SIGNIFICANT_DECLINE = "Significant Decline"


@dataclass
class SubjectPerformance:
    """Performance data for a single subject"""
    subject: str
    previous_marks: float
    current_marks: float
    practical_marks: Optional[float] = None
    max_marks: float = 100.0
    
    @property
    def previous_percentage(self) -> float:
        return (self.previous_marks / self.max_marks) * 100
    
    @property
    def current_percentage(self) -> float:
        return (self.current_marks / self.max_marks) * 100
    
    @property
    def change(self) -> float:
        return self.current_marks - self.previous_marks
    
    @property
    def change_percentage(self) -> float:
        return ((self.current_marks - self.previous_marks) / self.previous_marks) * 100 if self.previous_marks > 0 else 0
    
    @property
    def performance_level(self) -> PerformanceLevel:
        pct = self.current_percentage
        if pct >= 90:
            return PerformanceLevel.EXCELLENT
        elif pct >= 75:
            return PerformanceLevel.GOOD
        elif pct >= 60:
            return PerformanceLevel.AVERAGE
        elif pct >= 40:
            return PerformanceLevel.BELOW_AVERAGE
        else:
            return PerformanceLevel.POOR
    
    @property
    def trend(self) -> TrendDirection:
        change_pct = self.change_percentage
        if change_pct >= 20:
            return TrendDirection.SIGNIFICANT_IMPROVEMENT
        elif change_pct >= 5:
            return TrendDirection.IMPROVEMENT
        elif change_pct >= -5:
            return TrendDirection.STABLE
        elif change_pct >= -20:
            return TrendDirection.DECLINE
        else:
            return TrendDirection.SIGNIFICANT_DECLINE


@dataclass
class StudentProfile:
    """Complete student profile with all attributes"""
    student_id: str
    gender: str
    class_level: int
    study_hours: float
    attendance: float
    sleep_hours: float
    screen_time: float
    physical_activity: float
    stress_level: str
    exam_anxiety: str
    subjects: List[SubjectPerformance]
    
    @property
    def overall_average(self) -> float:
        return np.mean([s.current_percentage for s in self.subjects])
    
    @property
    def overall_trend(self) -> TrendDirection:
        avg_change = np.mean([s.change_percentage for s in self.subjects])
        if avg_change >= 15:
            return TrendDirection.SIGNIFICANT_IMPROVEMENT
        elif avg_change >= 5:
            return TrendDirection.IMPROVEMENT
        elif avg_change >= -5:
            return TrendDirection.STABLE
        elif avg_change >= -15:
            return TrendDirection.DECLINE
        else:
            return TrendDirection.SIGNIFICANT_DECLINE
    
    @property
    def weak_subjects(self) -> List[SubjectPerformance]:
        return [s for s in self.subjects if s.performance_level in [PerformanceLevel.BELOW_AVERAGE, PerformanceLevel.POOR]]
    
    @property
    def strong_subjects(self) -> List[SubjectPerformance]:
        return [s for s in self.subjects if s.performance_level in [PerformanceLevel.EXCELLENT, PerformanceLevel.GOOD]]
    
    @property
    def declining_subjects(self) -> List[SubjectPerformance]:
        return [s for s in self.subjects if s.trend in [TrendDirection.DECLINE, TrendDirection.SIGNIFICANT_DECLINE]]


class StudentPerformanceAnalyzer:
    """
    Main analyzer class for student performance analysis.
    
    WHY this class exists:
    - Centralizes all analysis logic in one place
    - Provides consistent interface for different analysis types
    - Enables easy testing and validation
    - Supports both individual and cohort analysis
    
    CONCEPTS USED:
    - Object-oriented design for maintainability
    - Dataclasses for type-safe data structures
    - Statistical methods for significance testing
    - ML pipelines for predictive modeling
    """
    
    def __init__(self, data_path: Optional[str] = None):
        self.data_path = data_path
        self.df: Optional[pd.DataFrame] = None
        self.students: List[StudentProfile] = []
        self.subject_columns = [
            'Maths', 'Science', 'English', 'Hindi', 'Social Science'
        ]
        self.previous_cols = [f'{sub} Previous' for sub in self.subject_columns]
        self.current_cols = [f'{sub} Current' for sub in self.subject_columns]
        
        # ML models for prediction
        self.improvement_model = None
        self.performance_predictor = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """Load and validate student data"""
        path = filepath or self.data_path
        if not path:
            raise ValueError("No data path provided")
            
        self.df = pd.read_csv(path)
        self._validate_data()
        self._parse_students()
        return self.df
    
    def _validate_data(self):
        """Validate data integrity and completeness"""
        required_cols = ['Student ID'] + self.previous_cols + self.current_cols
        missing = [c for c in required_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Handle missing values
        numeric_cols = self.previous_cols + self.current_cols
        self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].median())
        
        # Handle missing attendance
        if 'Attendance (%)' in self.df.columns:
            self.df['Attendance (%)'] = self.df['Attendance (%)'].fillna(self.df['Attendance (%)'].median())
    
    def _parse_students(self):
        """Parse DataFrame into StudentProfile objects"""
        self.students = []
        for _, row in self.df.iterrows():
            subjects = []
            for i, sub in enumerate(self.subject_columns):
                prev_col = self.previous_cols[i]
                curr_col = self.current_cols[i]
                
                subjects.append(SubjectPerformance(
                    subject=sub,
                    previous_marks=row[prev_col],
                    current_marks=row[curr_col],
                    max_marks=100.0
                ))
            
            profile = StudentProfile(
                student_id=row['Student ID'],
                gender=row.get('Gender', 'Unknown'),
                class_level=row.get('Class', 10),
                study_hours=row.get('Study Hours (per day)', 0),
                attendance=row.get('Attendance (%)', 0),
                sleep_hours=row.get('Sleep Hours', 0),
                screen_time=row.get('Screen Time (hrs/day)', 0),
                physical_activity=row.get('Physical Activity (hrs/week)', 0),
                stress_level=row.get('Stress Level', 'Medium'),
                exam_anxiety=row.get('Exam Anxiety', 'No'),
                subjects=subjects
            )
            self.students.append(profile)
    
    def analyze_individual(self, student_id: str) -> Dict[str, Any]:
        """
        Comprehensive analysis for a single student.
        
        WHY: Provides detailed insights for personalized guidance
        CONCEPTS: Statistical analysis, trend detection, performance categorization
        """
        student = next((s for s in self.students if s.student_id == student_id), None)
        if not student:
            raise ValueError(f"Student {student_id} not found")
        
        analysis = {
            'student_id': student_id,
            'profile': {
                'class': student.class_level,
                'gender': student.gender,
                'study_hours': student.study_hours,
                'attendance': student.attendance,
                'sleep_hours': student.sleep_hours,
                'screen_time': student.screen_time,
                'physical_activity': student.physical_activity,
                'stress_level': student.stress_level,
                'exam_anxiety': student.exam_anxiety
            },
            'overall_performance': {
                'average_percentage': round(student.overall_average, 2),
                'performance_level': student.overall_average >= 75 and 'Good' or 'Needs Improvement',
                'trend': student.overall_trend.value
            },
            'subject_analysis': [],
            'weak_areas': [],
            'strong_areas': [],
            'declining_subjects': [],
            'recommendations': []
        }
        
        # Subject-wise analysis
        for subj in student.subjects:
            subj_data = {
                'subject': subj.subject,
                'previous_marks': subj.previous_marks,
                'current_marks': subj.current_marks,
                'previous_percentage': round(subj.previous_percentage, 2),
                'current_percentage': round(subj.current_percentage, 2),
                'change': round(subj.change, 2),
                'change_percentage': round(subj.change_percentage, 2),
                'performance_level': subj.performance_level.value,
                'trend': subj.trend.value
            }
            analysis['subject_analysis'].append(subj_data)
            
            if subj.performance_level in [PerformanceLevel.BELOW_AVERAGE, PerformanceLevel.POOR]:
                analysis['weak_areas'].append(subj.subject)
            if subj.performance_level in [PerformanceLevel.EXCELLENT, PerformanceLevel.GOOD]:
                analysis['strong_areas'].append(subj.subject)
            if subj.trend in [TrendDirection.DECLINE, TrendDirection.SIGNIFICANT_DECLINE]:
                analysis['declining_subjects'].append(subj.subject)
        
        # Generate recommendations
        analysis['recommendations'] = self._generate_recommendations(student)
        
        return analysis
    
    def _generate_recommendations(self, student: StudentProfile) -> List[Dict[str, str]]:
        """Generate personalized recommendations based on analysis"""
        recommendations = []
        
        # Study hours recommendation
        if student.study_hours < 2:
            recommendations.append({
                'category': 'Study Habits',
                'priority': 'High',
                'recommendation': f'Increase daily study hours from {student.study_hours} to at least 3 hours',
                'reason': 'Low study hours correlate with lower performance across subjects'
            })
        elif student.study_hours < 3:
            recommendations.append({
                'category': 'Study Habits',
                'priority': 'Medium',
                'recommendation': f'Consider increasing study hours from {student.study_hours} to 3-4 hours daily',
                'reason': 'Additional focused study time can improve weak subjects'
            })
        
        # Attendance recommendation
        if student.attendance < 75:
            recommendations.append({
                'category': 'Attendance',
                'priority': 'High',
                'recommendation': f'Improve attendance from {student.attendance:.1f}% to above 85%',
                'reason': 'Regular attendance is crucial for understanding concepts and practical sessions'
            })
        
        # Sleep recommendation
        if student.sleep_hours < 7:
            recommendations.append({
                'category': 'Health & Wellbeing',
                'priority': 'High',
                'recommendation': f'Increase sleep from {student.sleep_hours} hours to 7-8 hours',
                'reason': 'Adequate sleep improves memory consolidation and cognitive performance'
            })
        
        # Screen time recommendation
        if student.screen_time > 6:
            recommendations.append({
                'category': 'Digital Wellbeing',
                'priority': 'Medium',
                'recommendation': f'Reduce recreational screen time from {student.screen_time} hours to under 4 hours',
                'reason': 'Excessive screen time reduces study efficiency and sleep quality'
            })
        
        # Physical activity recommendation
        if student.physical_activity < 3:
            recommendations.append({
                'category': 'Physical Health',
                'priority': 'Medium',
                'recommendation': f'Increase physical activity from {student.physical_activity} to at least 3-5 hours/week',
                'reason': 'Regular exercise improves focus, reduces stress, and enhances academic performance'
            })
        
        # Subject-specific recommendations
        for subj in student.weak_subjects:
            recommendations.append({
                'category': f'Academic - {subj}',
                'priority': 'High',
                'recommendation': f'Focus on {subj} - current score: {next(s.current_percentage for s in student.subjects if s.subject == subj):.1f}%',
                'reason': f'{subj} is a weak area requiring targeted practice and concept revision'
            })
        
        for subj in student.declining_subjects:
            change = next(s.change_percentage for s in student.subjects if s.subject == subj)
            recommendations.append({
                'category': f'Academic - {subj}',
                'priority': 'High',
                'recommendation': f'Address declining trend in {subj} ({change:.1f}% decline)',
                'reason': 'Early intervention prevents further decline and builds foundation'
            })
        
        # Stress and anxiety recommendations
        if student.stress_level == 'High':
            recommendations.append({
                'category': 'Mental Health',
                'priority': 'High',
                'recommendation': 'Practice stress management techniques (meditation, deep breathing, regular breaks)',
                'reason': 'High stress impairs cognitive function and exam performance'
            })
        
        if student.exam_anxiety == 'Yes':
            recommendations.append({
                'category': 'Mental Health',
                'priority': 'High',
                'recommendation': 'Use exam preparation strategies: mock tests, time management, relaxation techniques',
                'reason': 'Exam anxiety can be managed with structured preparation and practice'
            })
        
        return recommendations
    
    def analyze_cohort(self) -> Dict[str, Any]:
        """
        Analyze entire cohort for patterns and insights.
        
        WHY: Identifies systemic issues and cohort-level trends
        CONCEPTS: Descriptive statistics, group comparisons, correlation analysis
        """
        if not self.students:
            raise ValueError("No student data loaded")
        
        n_students = len(self.students)
        
        # Overall statistics
        all_current = [s.overall_average for s in self.students]
        all_previous = [np.mean([sub.previous_percentage for sub in s.subjects]) for s in self.students]
        
        # Subject-wise cohort analysis
        subject_stats = {}
        for sub_name in self.subject_columns:
            prev_scores = [next(s.previous_percentage for s in student.subjects if s.subject == sub_name) 
                          for student in self.students]
            curr_scores = [next(s.current_percentage for s in student.subjects if s.subject == sub_name) 
                          for student in self.students]
            
            # Statistical test for significant change
            stat, p_value = wilcoxon(curr_scores, prev_scores, alternative='two-sided')
            
            subject_stats[sub_name] = {
                'previous_mean': round(np.mean(prev_scores), 2),
                'current_mean': round(np.mean(curr_scores), 2),
                'mean_change': round(np.mean(curr_scores) - np.mean(prev_scores), 2),
                'std_current': round(np.std(curr_scores), 2),
                'improvement_significant': p_value < 0.05,
                'p_value': round(p_value, 4),
                'students_improved': sum(1 for c, p in zip(curr_scores, prev_scores) if c > p),
                'students_declined': sum(1 for c, p in zip(curr_scores, prev_scores) if c < p),
                'students_stable': sum(1 for c, p in zip(curr_scores, prev_scores) if c == p)
            }
        
        # Performance distribution
        performance_dist = {}
        for level in PerformanceLevel:
            count = sum(1 for s in self.students 
                       for subj in s.subjects 
                       if subj.performance_level == level)
            performance_dist[level.value] = count
        
        # Correlation analysis
        correlations = self._compute_correlations()
        
        # Stress level analysis
        stress_analysis = self._analyze_stress_impact()
        
        # Attendance impact
        attendance_analysis = self._analyze_attendance_impact()
        
        return {
            'cohort_size': n_students,
            'overall_statistics': {
                'mean_previous': round(np.mean(all_previous), 2),
                'mean_current': round(np.mean(all_current), 2),
                'mean_improvement': round(np.mean(all_current) - np.mean(all_previous), 2),
                'std_current': round(np.std(all_current), 2)
            },
            'subject_analysis': subject_stats,
            'performance_distribution': performance_dist,
            'correlations': correlations,
            'stress_impact': stress_analysis,
            'attendance_impact': attendance_analysis,
            'key_insights': self._generate_cohort_insights(subject_stats, correlations)
        }
    
    def _compute_correlations(self) -> Dict[str, float]:
        """Compute correlations between factors and performance"""
        if not self.df is not None:
            return {}
        
        # Prepare numeric data
        numeric_df = self.df.select_dtypes(include=[np.number])
        
        # Add overall current average
        current_avg = []
        for _, row in self.df.iterrows():
            curr_scores = [row[col] for col in self.current_cols]
            current_avg.append(np.mean(curr_scores))
        
        numeric_df['Overall_Current_Avg'] = current_avg
        
        # Compute correlations with overall performance
        target_corrs = numeric_df.corr()['Overall_Current_Avg'].drop('Overall_Current_Avg')
        
        return {k: round(v, 3) for k, v in target_corrs.items() if not np.isnan(v)}
    
    def _analyze_stress_impact(self) -> Dict[str, Any]:
        """Analyze impact of stress levels on performance"""
        stress_groups = {}
        for level in ['Low', 'Medium', 'High']:
            students_in_level = [s for s in self.students if s.stress_level == level]
            if students_in_level:
                avg_perf = np.mean([s.overall_average for s in students_in_level])
                stress_groups[level] = {
                    'count': len(students_in_level),
                    'avg_performance': round(avg_perf, 2),
                    'percentage': round(len(students_in_level) / len(self.students) * 100, 1)
                }
        
        # ANOVA test
        groups = [[s.overall_average for s in self.students if s.stress_level == level] 
                  for level in ['Low', 'Medium', 'High'] if any(s.stress_level == level for s in self.students)]
        
        anova_result = None
        if len(groups) >= 2 and all(len(g) > 1 for g in groups):
            f_stat, p_val = stats.f_oneway(*groups)
            anova_result = {'f_statistic': round(f_stat, 3), 'p_value': round(p_val, 4)}
        
        return {
            'by_stress_level': stress_groups,
            'anova_test': anova_result
        }
    
    def _analyze_attendance_impact(self) -> Dict[str, Any]:
        """Analyze impact of attendance on performance"""
        # Bin attendance
        bins = [0, 60, 75, 85, 100]
        labels = ['<60%', '60-75%', '75-85%', '>85%']
        
        attendance_groups = {}
        for i, label in enumerate(labels):
            low, high = bins[i], bins[i+1]
            students_in_bin = [s for s in self.students if low <= s.attendance < high]
            if students_in_bin:
                avg_perf = np.mean([s.overall_average for s in students_in_bin])
                attendance_groups[label] = {
                    'count': len(students_in_bin),
                    'avg_performance': round(avg_perf, 2)
                }
        
        return attendance_groups
    
    def _generate_cohort_insights(self, subject_stats: Dict, correlations: Dict) -> List[str]:
        """Generate key insights from cohort analysis"""
        insights = []
        
        # Subject insights
        most_improved = max(subject_stats.items(), key=lambda x: x[1]['mean_change'])
        most_declined = min(subject_stats.items(), key=lambda x: x[1]['mean_change'])
        
        insights.append(f"Most improved subject: {most_improved[0]} (+{most_improved[1]['mean_change']}%)")
        insights.append(f"Most declined subject: {most_declined[0]} ({most_declined[1]['mean_change']}%)")
        
        # Correlation insights
        if correlations:
            top_positive = max(correlations.items(), key=lambda x: x[1])
            top_negative = min(correlations.items(), key=lambda x: x[1])
            
            if top_positive[1] > 0.3:
                insights.append(f"Strongest positive correlation: {top_positive[0]} (r={top_positive[1]})")
            if top_negative[1] < -0.3:
                insights.append(f"Strongest negative correlation: {top_negative[0]} (r={top_negative[1]})")
        
        return insights
    
    def train_prediction_models(self) -> Dict[str, Any]:
        """
        Train ML models to predict performance improvement.
        
        WHY: Enables predictive guidance for students
        CONCEPTS: Supervised learning, feature engineering, cross-validation, model comparison
        """
        if self.df is None:
            raise ValueError("No data loaded")
        
        # Prepare features and targets
        feature_cols = ['Study Hours (per day)', 'Attendance (%)', 'Sleep Hours', 
                       'Screen Time (hrs/day)', 'Physical Activity (hrs/week)',
                       'Class'] + self.previous_cols
        
        # Encode categorical variables
        df_ml = self.df.copy()
        categorical_cols = ['Gender', 'Stress Level', 'Exam Anxiety']
        
        for col in categorical_cols:
            if col in df_ml.columns:
                le = LabelEncoder()
                df_ml[col + '_encoded'] = le.fit_transform(df_ml[col].astype(str))
                self.label_encoders[col] = le
                feature_cols.append(col + '_encoded')
        
        # Target: average improvement across subjects
        df_ml['avg_improvement'] = df_ml[self.current_cols].mean(axis=1) - df_ml[self.previous_cols].mean(axis=1)
        
        # Prepare X and y
        available_features = [c for c in feature_cols if c in df_ml.columns]
        X = df_ml[available_features].fillna(df_ml[available_features].median())
        y = df_ml['avg_improvement']
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train multiple models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        results = {}
        best_model = None
        best_score = -np.inf
        
        for name, model in models.items():
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
            
            # Train on full training set
            model.fit(X_train_scaled, y_train)
            
            # Test predictions
            y_pred = model.predict(X_test_scaled)
            
            results[name] = {
                'cv_r2_mean': round(cv_scores.mean(), 3),
                'cv_r2_std': round(cv_scores.std(), 3),
                'test_r2': round(r2_score(y_test, y_pred), 3),
                'test_mae': round(mean_absolute_error(y_test, y_pred), 3),
                'test_rmse': round(np.sqrt(mean_squared_error(y_test, y_pred)), 3)
            }
            
            if cv_scores.mean() > best_score:
                best_score = cv_scores.mean()
                best_model = model
        
        self.improvement_model = best_model
        self.performance_predictor = best_model
        
        # Feature importance for best model (if available)
        feature_importance = {}
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = dict(zip(available_features, best_model.feature_importances_))
            feature_importance = {k: round(v, 4) for k, v in sorted(feature_importance.items(), key=lambda x: -x[1])}
        elif hasattr(best_model, 'coef_'):
            feature_importance = dict(zip(available_features, np.abs(best_model.coef_)))
            feature_importance = {k: round(v, 4) for k, v in sorted(feature_importance.items(), key=lambda x: -x[1])}
        
        return {
            'model_comparison': results,
            'best_model': type(best_model).__name__,
            'feature_importance': feature_importance,
            'features_used': available_features
        }
    
    def predict_improvement(self, student_id: str) -> Dict[str, Any]:
        """Predict expected improvement for a student by ID"""
        if self.improvement_model is None:
            self.train_prediction_models()
        
        # Get student profile from DataFrame
        student_data = self.df[self.df['Student ID'] == student_id]
        if student_data.empty:
            raise ValueError(f"Student {student_id} not found")
        student_data = student_data.iloc[0]
        
        # Build profile dict with correct feature names (matching DataFrame columns)
        student_profile = {
            'Study Hours (per day)': student_data['Study Hours (per day)'],
            'Attendance (%)': student_data['Attendance (%)'],
            'Sleep Hours': student_data['Sleep Hours'],
            'Screen Time (hrs/day)': student_data['Screen Time (hrs/day)'],
            'Physical Activity (hrs/week)': student_data['Physical Activity (hrs/week)'],
            'Class': student_data['Class'],
            'Gender': student_data['Gender'],
            'Stress Level': student_data['Stress Level'],
            'Exam Anxiety': student_data['Exam Anxiety']
        }
        
        # Add previous scores
        for col in self.previous_cols:
            student_profile[col] = student_data[col]
        
        # Prepare features
        features = []
        feature_names = ['Study Hours (per day)', 'Attendance (%)', 'Sleep Hours', 
                        'Screen Time (hrs/day)', 'Physical Activity (hrs/week)',
                        'Class'] + self.previous_cols
        
        for fname in feature_names:
            if fname in student_profile:
                features.append(student_profile[fname])
            else:
                features.append(0)  # Default
        
        # Add encoded categorical
        for col, le in self.label_encoders.items():
            val = student_profile.get(col, le.classes_[0])
            try:
                encoded = le.transform([str(val)])[0]
            except:
                encoded = 0
            features.append(encoded)
        
        # Scale and predict
        features_scaled = self.scaler.transform([features])
        predicted_improvement = self.improvement_model.predict(features_scaled)[0]
        
        current_avg = np.mean([student_data[col] for col in self.current_cols])
        predicted_avg = current_avg + predicted_improvement
        
        return {
            'current_average': round(current_avg, 1),
            'predicted_average': round(predicted_avg, 1),
            'improvement': round(predicted_improvement, 1),
            'model_used': type(self.improvement_model).__name__,
            'confidence': 0.8 if hasattr(self.improvement_model, 'feature_importances_') else 0.5
        }
    
    def export_analysis_report(self, student_id: str, filepath: str):
        """Export detailed analysis report for a student"""
        analysis = self.analyze_individual(student_id)
        
        report = {
            'student_analysis': analysis,
            'generated_at': pd.Timestamp.now().isoformat(),
            'analyzer_version': '1.0.0'
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        return report


# Utility functions for easy access
def load_analyzer(data_path: str) -> StudentPerformanceAnalyzer:
    """Factory function to create and load analyzer"""
    analyzer = StudentPerformanceAnalyzer(data_path)
    analyzer.load_data()
    return analyzer


def quick_analysis(data_path: str, student_id: str) -> Dict:
    """Quick analysis for a single student"""
    analyzer = load_analyzer(data_path)
    return analyzer.analyze_individual(student_id)


def cohort_summary(data_path: str) -> Dict:
    """Quick cohort summary"""
    analyzer = load_analyzer(data_path)
    return analyzer.analyze_cohort()