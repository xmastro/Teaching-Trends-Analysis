"""
Script to generate a fictional dataset of students and teachers at a public high school.
This data simulates real-world relationships between student/teacher attributes and academic performance.
"""

import pandas as pd
import numpy as np
import os

def generate_school_data(num_students=500, num_teachers=50, random_seed=42):
    """
    Generate a fictional school dataset with students and teachers.
    
    Parameters:
    - num_students: Number of students to generate
    - num_teachers: Number of teachers to generate
    - random_seed: For reproducibility
    """
    
    np.random.seed(random_seed)
    
    ### Generate Teacher Data
    teachers = []
    for teacher_id in range(1, num_teachers + 1):
        years_experience = np.random.randint(0, 35)
        education_level = np.random.choice(['Bachelor\'s', 'Master\'s', 'PhD'], p=[0.6, 0.3, 0.1])
        teaching_style = np.random.choice(['Traditional', 'Blended', 'Progressive'], p=[0.4, 0.35, 0.25])
        class_size = np.random.randint(20, 36)
        
        teachers.append({
            'teacher_id': teacher_id,
            'years_experience': years_experience,
            'education_level': education_level,
            'teaching_style': teaching_style,
            'class_size': class_size
        })
    
    teachers_df = pd.DataFrame(teachers)
    
    ### Generate Student Data
    students = []
    for student_id in range(1, num_students + 1):
        grade_level = np.random.randint(9, 13)
        background = np.random.choice(['Urban', 'Suburban', 'Rural'], p=[0.35, 0.45, 0.20])
        
        ### Number of extracurriculars (this will affect GPA)
        extracurriculars = np.random.randint(0, 9)
        
        ### Hours spent on homework per week
        homework_hours = np.random.normal(6, 2)
        homework_hours = np.clip(homework_hours, 1, 15)
        
        ### Assign to a teacher
        teacher_id = np.random.randint(1, num_teachers + 1)
        teacher = teachers_df[teachers_df['teacher_id'] == teacher_id].iloc[0]
        
        ### Calculate GPA with multiple influences
        base_gpa = 3.0
        
        ### Extracurriculars have positive effect 
        gpa = base_gpa + (extracurriculars * 0.12)
        
        ### Homework hours have positive effect
        gpa += (homework_hours - 6) * 0.08
        
        ### Teacher experience has positive effect
        gpa += (teacher['years_experience'] / 10) * 0.1
        
        ### Teaching style effect
        if teacher['teaching_style'] == 'Progressive':
            gpa += 0.2
        elif teacher['teaching_style'] == 'Blended':
            gpa += 0.1
        
        ### Background effect
        if background == 'Suburban':
            gpa += 0.15
        elif background == 'Urban':
            gpa += 0.05
        
        ### Add random noise
        gpa += np.random.normal(0, 0.3)
        
        ### Clip GPA to valid range
        gpa = np.clip(gpa, 1.0, 4.0)
        
        ### Generate standardized test score (correlated with GPA)
        test_score = 50 + (gpa - 1.0) * 20 + np.random.normal(0, 5)
        test_score = np.clip(test_score, 0, 100)
        
        students.append({
            'student_id': student_id,
            'grade_level': grade_level,
            'background': background,
            'extracurriculars': extracurriculars,
            'homework_hours': round(homework_hours, 2),
            'teacher_id': teacher_id,
            'gpa': round(gpa, 2),
            'test_score': round(test_score, 2)
        })
    
    students_df = pd.DataFrame(students)
    
    ### Merge students with teacher information
    merged_df = students_df.merge(teachers_df, on='teacher_id', how='left')
    
    ### Create output directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    ### Save to CSV
    merged_df.to_csv('data/school_data.csv', index=False)
    
    print(f"✓ Generated dataset with {num_students} students and {num_teachers} teachers")
    print(f"✓ Data saved to 'data/school_data.csv'")
    print(f"\nDataset shape: {merged_df.shape}")
    print(f"\nFirst few rows:")
    print(merged_df.head())
    
    return merged_df


if __name__ == '__main__':
    generate_school_data()