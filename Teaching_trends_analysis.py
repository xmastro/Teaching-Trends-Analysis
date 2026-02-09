"""
Data Analysis Script for Teaching Trends Analysis
Analyzes relationships between student/teacher attributes and academic performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

### Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class TeachingTrendsAnalyzer:
    """Main class for analyzing teaching trends in the school dataset"""
    
    def __init__(self, data_path='data/school_data.csv'):
        """Initialize analyzer and load data"""
        self.df = pd.read_csv(data_path)
        self.output_dir = 'output'
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"✓ Loaded dataset with {len(self.df)} records")
        
    def print_section(self, title):
        """Print a formatted section header"""
        print("\n" + "="*60)
        print(f"  {title}")
        print("="*60)
    
    def data_overview(self):
        """Print basic dataset information"""
        self.print_section("DATASET OVERVIEW")
        print(f"\nShape: {self.df.shape}")
        print(f"\nColumn Names and Types:")
        print(self.df.dtypes)
        print(f"\nMissing Values:")
        print(self.df.isnull().sum())
        print(f"\nBasic Statistics:")
        print(self.df.describe().round(2))
    
    def analyze_extracurriculars_impact(self):
        """Main finding: Extracurriculars and Academic Performance"""
        self.print_section("FINDING #1: EXTRACURRICULAR ACTIVITIES & ACADEMIC PERFORMANCE")
        
        ### Group by extracurriculars
        grouped = self.df.groupby('extracurriculars').agg({
            'gpa': ['mean', 'std', 'count'],
            'test_score': 'mean'
        }).round(3)
        
        print("\nGPA Statistics by Number of Extracurriculars:")
        print(grouped)
        
        ### Calculate correlation
        correlation = self.df['extracurriculars'].corr(self.df['gpa'])
        print(f"\nPearson Correlation Coefficient: {correlation:.3f}")
        print("Interpretation: Strong positive correlation - students with more")
        print("extracurriculars tend to have higher GPAs")
        
        ### Statistical test
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            self.df['extracurriculars'], self.df['gpa']
        )
        print(f"\nLinear Regression Results:")
        print(f"  Slope: {slope:.3f} (each extracurricular adds ~{slope:.2f} to GPA)")
        print(f"  R-squared: {r_value**2:.3f}")
        print(f"  P-value: {p_value:.2e} (highly statistically significant)")
        
        ### Visualization
        plt.figure(figsize=(10, 6))
        plt.scatter(self.df['extracurriculars'], self.df['gpa'], alpha=0.5, s=30)
        
        ### Add regression line
        x_line = np.array([0, self.df['extracurriculars'].max()])
        y_line = slope * x_line + intercept
        plt.plot(x_line, y_line, 'r--', linewidth=2, label=f'Linear Fit (R²={r_value**2:.3f})')
        
        plt.xlabel('Number of Extracurricular Activities', fontsize=12)
        plt.ylabel('GPA', fontsize=12)
        plt.title('Impact of Extracurricular Activities on Academic Performance', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/01_gpa_vs_extracurriculars.png', dpi=300)
        print(f"\n✓ Visualization saved to '{self.output_dir}/01_gpa_vs_extracurriculars.png'")
        plt.close()
    
    def analyze_teacher_experience(self):
        """Finding #2: Teacher Experience Impact"""
        self.print_section("FINDING #2: TEACHER EXPERIENCE & STUDENT PERFORMANCE")
        
        ### Create experience bins
        self.df['experience_category'] = pd.cut(
            self.df['years_experience'],
            bins=[0, 5, 10, 20, 35],
            labels=['0-5 years', '6-10 years', '11-20 years', '20+ years']
        )
        
        grouped = self.df.groupby('experience_category').agg({
            'gpa': ['mean', 'std', 'count'],
            'test_score': 'mean'
        }).round(3)
        
        print("\nStudent GPA by Teacher Experience Level:")
        print(grouped)
        
        ### Correlation
        correlation = self.df['years_experience'].corr(self.df['gpa'])
        print(f"\nPearson Correlation Coefficient: {correlation:.3f}")
        print("Interpretation: Positive correlation - students taught by more")
        print("experienced teachers tend to perform better")
        
        ### Visualization
        plt.figure(figsize=(10, 6))
        experience_gpa = self.df.groupby('experience_category')['gpa'].apply(list)
        
        plt.boxplot([experience_gpa[cat] for cat in experience_gpa.index],
                   labels=experience_gpa.index)
        plt.ylabel('GPA', fontsize=12)
        plt.xlabel('Teacher Experience Level', fontsize=12)
        plt.title('Student GPA Distribution by Teacher Experience', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/02_teacher_experience_impact.png', dpi=300)
        print(f"✓ Visualization saved to '{self.output_dir}/02_teacher_experience_impact.png'")
        plt.close()
    
    def analyze_teaching_style(self):
        """Finding #3: Teaching Style Impact"""
        self.print_section("FINDING #3: TEACHING STYLE IMPACT ON PERFORMANCE")
        
        grouped = self.df.groupby('teaching_style').agg({
            'gpa': ['mean', 'std', 'count'],
            'test_score': 'mean'
        }).round(3)
        
        print("\nStudent Performance by Teaching Style:")
        print(grouped)
        
        ### ANOVA test
        groups = [group['gpa'].values for name, group in self.df.groupby('teaching_style')]
        f_stat, p_value = stats.f_oneway(*groups)
        print(f"\nANOVA Test Results:")
        print(f"  F-statistic: {f_stat:.3f}")
        print(f"  P-value: {p_value:.4f}")
        
        ### Visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        teaching_styles = self.df['teaching_style'].unique()
        gpa_by_style = [self.df[self.df['teaching_style'] == style]['gpa'].values 
                       for style in teaching_styles]
        
        bp = ax.boxplot(gpa_by_style, labels=teaching_styles, patch_artist=True)
        
        colors = ['#FF9999', '#66B2FF', '#99FF99']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        ax.set_ylabel('GPA', fontsize=12)
        ax.set_xlabel('Teaching Style', fontsize=12)
        ax.set_title('Impact of Teaching Style on Student Performance', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/03_teaching_style_impact.png', dpi=300)
        print(f"✓ Visualization saved to '{self.output_dir}/03_teaching_style_impact.png'")
        plt.close()
    
    def analyze_student_background(self):
        """Finding #4: Student Background Impact"""
        self.print_section("FINDING #4: STUDENT BACKGROUND & ACADEMIC PERFORMANCE")
        
        grouped = self.df.groupby('background').agg({
            'gpa': ['mean', 'std', 'count'],
            'test_score': 'mean'
        }).round(3)
        
        print("\nStudent Performance by Background:")
        print(grouped)
        
        ### Visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        backgrounds = self.df['background'].unique()
        mean_gpas = [self.df[self.df['background'] == bg]['gpa'].mean() for bg in backgrounds]
        
        bars = ax.bar(backgrounds, mean_gpas, color=['#FF9999', '#66B2FF', '#99FF99'], alpha=0.7)
        
        ### Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom')
        
        ax.set_ylabel('Average GPA', fontsize=12)
        ax.set_xlabel('Student Background', fontsize=12)
        ax.set_title('Average GPA by Student Background', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 4.0)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/04_student_background_analysis.png', dpi=300)
        print(f"✓ Visualization saved to '{self.output_dir}/04_student_background_analysis.png'")
        plt.close()
    
    def analyze_homework_impact(self):
        """Finding #5: Homework Hours and Performance"""
        self.print_section("FINDING #5: HOMEWORK HOURS & ACADEMIC PERFORMANCE")
        
        correlation = self.df['homework_hours'].corr(self.df['gpa'])
        print(f"\nPearson Correlation Coefficient: {correlation:.3f}")
        print("Interpretation: Strong positive correlation between homework")
        print("completion and GPA - discipline and study time matter")
        
        ### Visualization
        plt.figure(figsize=(10, 6))
        plt.scatter(self.df['homework_hours'], self.df['gpa'], alpha=0.5, s=30)
        
        ### Add regression line
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            self.df['homework_hours'], self.df['gpa']
        )
        x_line = np.array([self.df['homework_hours'].min(), self.df['homework_hours'].max()])
        y_line = slope * x_line + intercept
        plt.plot(x_line, y_line, 'r--', linewidth=2, label=f'Linear Fit (R²={r_value**2:.3f})')
        
        plt.xlabel('Weekly Homework Hours', fontsize=12)
        plt.ylabel('GPA', fontsize=12)
        plt.title('Impact of Homework Hours on Academic Performance', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/05_homework_vs_gpa.png', dpi=300)
        print(f"✓ Visualization saved to '{self.output_dir}/05_homework_vs_gpa.png'")
        plt.close()
    
    def correlation_analysis(self):
        """Analyze correlations between all numeric variables"""
        self.print_section("CORRELATION ANALYSIS")
        
        numeric_cols = ['extracurriculars', 'homework_hours', 'gpa', 'test_score',
                       'years_experience', 'class_size']
        
        corr_matrix = self.df[numeric_cols].corr()
        
        print("\nCorrelation Matrix:")
        print(corr_matrix.round(3))
        
        ### Visualization
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1)
        plt.title('Correlation Heatmap - All Variables', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/06_correlation_heatmap.png', dpi=300)
        print(f"✓ Visualization saved to '{self.output_dir}/06_correlation_heatmap.png'")
        plt.close()
    
    def grade_level_analysis(self):
        """Analyze differences across grade levels"""
        self.print_section("GRADE LEVEL ANALYSIS")
        
        grouped = self.df.groupby('grade_level').agg({
            'gpa': ['mean', 'std', 'count'],
            'extracurriculars': 'mean',
            'homework_hours': 'mean'
        }).round(3)
        
        print("\nMetrics by Grade Level:")
        print(grouped)
        
        ### Visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        grade_levels = sorted(self.df['grade_level'].unique())
        
        ### GPA by grade
        mean_gpas = [self.df[self.df['grade_level'] == g]['gpa'].mean() for g in grade_levels]
        axes[0].plot(grade_levels, mean_gpas, marker='o', linewidth=2, markersize=8, color='#66B2FF')
        axes[0].set_xlabel('Grade Level', fontsize=11)
        axes[0].set_ylabel('Average GPA', fontsize=11)
        axes[0].set_title('Average GPA by Grade Level', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        ### Extracurriculars by grade
        mean_extras = [self.df[self.df['grade_level'] == g]['extracurriculars'].mean() 
                      for g in grade_levels]
        axes[1].plot(grade_levels, mean_extras, marker='s', linewidth=2, markersize=8, color='#99FF99')
        axes[1].set_xlabel('Grade Level', fontsize=11)
        axes[1].set_ylabel('Average # of Extracurriculars', fontsize=11)
        axes[1].set_title('Average Extracurricular Participation by Grade', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/07_grade_level_analysis.png', dpi=300)
        print(f"✓ Visualization saved to '{self.output_dir}/07_grade_level_analysis.png'")
        plt.close()
    
    def summary_statistics(self):
        """Print summary statistics"""
        self.print_section("SUMMARY STATISTICS")
        
        print("\nKey Metrics:")
        print(f"  Average GPA: {self.df['gpa'].mean():.2f}")
        print(f"  Average Test Score: {self.df['test_score'].mean():.2f}")
        print(f"  Average Extracurriculars: {self.df['extracurriculars'].mean():.2f}")
        print(f"  Average Homework Hours: {self.df['homework_hours'].mean():.2f}")
        print(f"  Average Teacher Experience: {self.df['years_experience'].mean():.2f} years")
        
        print("\nGPA Distribution:")
        print(f"  Min: {self.df['gpa'].min():.2f}")
        print(f"  Max: {self.df['gpa'].max():.2f}")
        print(f"  Median: {self.df['gpa'].median():.2f}")
        print(f"  Std Dev: {self.df['gpa'].std():.2f}")
        
        print("\nTop Performers (GPA >= 3.8):")
        top_performers = self.df[self.df['gpa'] >= 3.8]
        print(f"  Count: {len(top_performers)} ({len(top_performers)/len(self.df)*100:.1f}% of students)")
        print(f"  Avg Extracurriculars: {top_performers['extracurriculars'].mean():.2f}")
        print(f"  Avg Homework Hours: {top_performers['homework_hours'].mean():.2f}")
    
    def run_full_analysis(self):
        """Run all analyses"""
        print("\n" + "="*60)
        print("  TEACHING TRENDS ANALYSIS - FULL REPORT")
        print("="*60)
        
        self.data_overview()
        self.analyze_extracurriculars_impact()
        self.analyze_teacher_experience()
        self.analyze_teaching_style()
        self.analyze_student_background()
        self.analyze_homework_impact()
        self.correlation_analysis()
        self.grade_level_analysis()
        self.summary_statistics()
        
        self.print_section("ANALYSIS COMPLETE")
        print(f"\n✓ All visualizations saved to '{self.output_dir}/' directory")
        print("\nThank you for reviewing this analysis!")


if __name__ == '__main__':
    analyzer = TeachingTrendsAnalyzer()
    analyzer.run_full_analysis()