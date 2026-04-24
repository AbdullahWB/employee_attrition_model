import joblib
import numpy as np
import pandas as pd
import gradio as gr

from sklearn.base import BaseEstimator, TransformerMixin


class OutlierClipper(BaseEstimator, TransformerMixin):
    """
    Custom transformer used inside the saved sklearn pipeline.
    This must be included here so joblib can load the model correctly.
    """

    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.lower_bounds_ = X_df.quantile(self.lower_quantile)
        self.upper_bounds_ = X_df.quantile(self.upper_quantile)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        X_df = X_df.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1)
        return X_df.to_numpy()


MODEL_PATH = "employee_attrition_model.joblib"
model = joblib.load(MODEL_PATH)


def create_input_dataframe(
    age,
    business_travel,
    daily_rate,
    department,
    distance_from_home,
    education,
    education_field,
    environment_satisfaction,
    gender,
    hourly_rate,
    job_involvement,
    job_level,
    job_role,
    job_satisfaction,
    marital_status,
    monthly_income,
    monthly_rate,
    num_companies_worked,
    overtime,
    percent_salary_hike,
    performance_rating,
    relationship_satisfaction,
    stock_option_level,
    total_working_years,
    training_times_last_year,
    work_life_balance,
    years_at_company,
    years_in_current_role,
    years_since_last_promotion,
    years_with_curr_manager,
):
    data = pd.DataFrame(
        [
            {
                "Age": int(age),
                "BusinessTravel": business_travel,
                "DailyRate": int(daily_rate),
                "Department": department,
                "DistanceFromHome": int(distance_from_home),
                "Education": int(education),
                "EducationField": education_field,
                "EnvironmentSatisfaction": int(environment_satisfaction),
                "Gender": gender,
                "HourlyRate": int(hourly_rate),
                "JobInvolvement": int(job_involvement),
                "JobLevel": int(job_level),
                "JobRole": job_role,
                "JobSatisfaction": int(job_satisfaction),
                "MaritalStatus": marital_status,
                "MonthlyIncome": int(monthly_income),
                "MonthlyRate": int(monthly_rate),
                "NumCompaniesWorked": int(num_companies_worked),
                "OverTime": overtime,
                "PercentSalaryHike": int(percent_salary_hike),
                "PerformanceRating": int(performance_rating),
                "RelationshipSatisfaction": int(relationship_satisfaction),
                "StockOptionLevel": int(stock_option_level),
                "TotalWorkingYears": int(total_working_years),
                "TrainingTimesLastYear": int(training_times_last_year),
                "WorkLifeBalance": int(work_life_balance),
                "YearsAtCompany": int(years_at_company),
                "YearsInCurrentRole": int(years_in_current_role),
                "YearsSinceLastPromotion": int(years_since_last_promotion),
                "YearsWithCurrManager": int(years_with_curr_manager),
            }
        ]
    )

    # Same feature engineering used in the notebook
    data["IncomePerYearAtCompany"] = data["MonthlyIncome"] / (
        data["YearsAtCompany"] + 1
    )

    data["TotalSatisfaction"] = (
        data["EnvironmentSatisfaction"]
        + data["JobSatisfaction"]
        + data["RelationshipSatisfaction"]
        + data["WorkLifeBalance"]
    )

    data["IsYoungEmployee"] = (data["Age"] < 30).astype(int)
    data["LongDistanceFromHome"] = (data["DistanceFromHome"] > 10).astype(int)

    return data


def predict_attrition(
    age,
    business_travel,
    daily_rate,
    department,
    distance_from_home,
    education,
    education_field,
    environment_satisfaction,
    gender,
    hourly_rate,
    job_involvement,
    job_level,
    job_role,
    job_satisfaction,
    marital_status,
    monthly_income,
    monthly_rate,
    num_companies_worked,
    overtime,
    percent_salary_hike,
    performance_rating,
    relationship_satisfaction,
    stock_option_level,
    total_working_years,
    training_times_last_year,
    work_life_balance,
    years_at_company,
    years_in_current_role,
    years_since_last_promotion,
    years_with_curr_manager,
):
    input_df = create_input_dataframe(
        age,
        business_travel,
        daily_rate,
        department,
        distance_from_home,
        education,
        education_field,
        environment_satisfaction,
        gender,
        hourly_rate,
        job_involvement,
        job_level,
        job_role,
        job_satisfaction,
        marital_status,
        monthly_income,
        monthly_rate,
        num_companies_worked,
        overtime,
        percent_salary_hike,
        performance_rating,
        relationship_satisfaction,
        stock_option_level,
        total_working_years,
        training_times_last_year,
        work_life_balance,
        years_at_company,
        years_in_current_role,
        years_since_last_promotion,
        years_with_curr_manager,
    )

    probability_attrition = model.predict_proba(input_df)[0][1]
    probability_no_attrition = 1 - probability_attrition

    prediction = "Attrition" if probability_attrition >= 0.50 else "No Attrition"

    probabilities = {
        "No Attrition": float(probability_no_attrition),
        "Attrition": float(probability_attrition),
    }

    explanation = (
        f"Final Prediction: {prediction}\\n\\n"
        f"Probability of Attrition: {probability_attrition:.2%}\\n"
        f"Probability of No Attrition: {probability_no_attrition:.2%}\\n\\n"
    )

    if prediction == "Attrition":
        explanation += "The model predicts that this employee may leave the company."
    else:
        explanation += (
            "The model predicts that this employee is likely to stay with the company."
        )

    return probabilities, explanation


business_travel_choices = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
department_choices = ["Sales", "Research & Development", "Human Resources"]
education_field_choices = [
    "Life Sciences",
    "Medical",
    "Marketing",
    "Technical Degree",
    "Human Resources",
    "Other",
]
gender_choices = ["Male", "Female"]
job_role_choices = [
    "Sales Executive",
    "Research Scientist",
    "Laboratory Technician",
    "Manufacturing Director",
    "Healthcare Representative",
    "Manager",
    "Sales Representative",
    "Research Director",
    "Human Resources",
]
marital_status_choices = ["Single", "Married", "Divorced"]
overtime_choices = ["Yes", "No"]


with gr.Blocks(title="Employee Attrition Prediction System") as demo:
    gr.Markdown(
        """
        # Employee Attrition Prediction System

        This machine learning web app predicts whether an employee is likely to leave the company.

        The model was trained on the IBM HR Analytics Employee Attrition dataset using a complete machine learning pipeline with preprocessing, feature engineering, Random Forest classification, cross-validation, and hyperparameter tuning.
        """
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("## Employee Profile")

            age = gr.Slider(18, 60, value=35, step=1, label="Age")
            gender = gr.Dropdown(gender_choices, value="Male", label="Gender")
            marital_status = gr.Dropdown(
                marital_status_choices, value="Married", label="Marital Status"
            )
            education = gr.Slider(1, 5, value=3, step=1, label="Education Level")
            education_field = gr.Dropdown(
                education_field_choices, value="Life Sciences", label="Education Field"
            )
            department = gr.Dropdown(
                department_choices, value="Research & Development", label="Department"
            )
            job_role = gr.Dropdown(
                job_role_choices, value="Research Scientist", label="Job Role"
            )
            job_level = gr.Slider(1, 5, value=2, step=1, label="Job Level")

        with gr.Column():
            gr.Markdown("## Work and Salary Details")

            monthly_income = gr.Slider(
                1000, 20000, value=5000, step=100, label="Monthly Income"
            )
            daily_rate = gr.Slider(100, 1500, value=800, step=10, label="Daily Rate")
            hourly_rate = gr.Slider(30, 100, value=65, step=1, label="Hourly Rate")
            monthly_rate = gr.Slider(
                2000, 27000, value=14000, step=100, label="Monthly Rate"
            )
            percent_salary_hike = gr.Slider(
                10, 25, value=15, step=1, label="Percent Salary Hike"
            )
            stock_option_level = gr.Slider(
                0, 3, value=1, step=1, label="Stock Option Level"
            )
            overtime = gr.Dropdown(overtime_choices, value="No", label="OverTime")
            business_travel = gr.Dropdown(
                business_travel_choices, value="Travel_Rarely", label="Business Travel"
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown("## Experience Details")

            total_working_years = gr.Slider(
                0, 40, value=10, step=1, label="Total Working Years"
            )
            years_at_company = gr.Slider(
                0, 40, value=5, step=1, label="Years at Company"
            )
            years_in_current_role = gr.Slider(
                0, 20, value=3, step=1, label="Years in Current Role"
            )
            years_since_last_promotion = gr.Slider(
                0, 15, value=1, step=1, label="Years Since Last Promotion"
            )
            years_with_curr_manager = gr.Slider(
                0, 20, value=3, step=1, label="Years with Current Manager"
            )
            num_companies_worked = gr.Slider(
                0, 9, value=2, step=1, label="Number of Companies Worked"
            )
            training_times_last_year = gr.Slider(
                0, 6, value=2, step=1, label="Training Times Last Year"
            )
            distance_from_home = gr.Slider(
                1, 30, value=8, step=1, label="Distance From Home"
            )

        with gr.Column():
            gr.Markdown("## Satisfaction and Performance")

            environment_satisfaction = gr.Slider(
                1, 4, value=3, step=1, label="Environment Satisfaction"
            )
            job_satisfaction = gr.Slider(
                1, 4, value=3, step=1, label="Job Satisfaction"
            )
            relationship_satisfaction = gr.Slider(
                1, 4, value=3, step=1, label="Relationship Satisfaction"
            )
            work_life_balance = gr.Slider(
                1, 4, value=3, step=1, label="Work Life Balance"
            )
            job_involvement = gr.Slider(1, 4, value=3, step=1, label="Job Involvement")
            performance_rating = gr.Slider(
                3, 4, value=3, step=1, label="Performance Rating"
            )

    predict_button = gr.Button("Predict Employee Attrition")

    output_label = gr.Label(label="Prediction Probabilities")
    output_text = gr.Textbox(label="Prediction Explanation", lines=6)

    predict_button.click(
        fn=predict_attrition,
        inputs=[
            age,
            business_travel,
            daily_rate,
            department,
            distance_from_home,
            education,
            education_field,
            environment_satisfaction,
            gender,
            hourly_rate,
            job_involvement,
            job_level,
            job_role,
            job_satisfaction,
            marital_status,
            monthly_income,
            monthly_rate,
            num_companies_worked,
            overtime,
            percent_salary_hike,
            performance_rating,
            relationship_satisfaction,
            stock_option_level,
            total_working_years,
            training_times_last_year,
            work_life_balance,
            years_at_company,
            years_in_current_role,
            years_since_last_promotion,
            years_with_curr_manager,
        ],
        outputs=[output_label, output_text],
    )


if __name__ == "__main__":
    demo.launch()
