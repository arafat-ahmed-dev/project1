# Gradio app
import utils.http_session
import utils.transport
import utils.session
import gradio as gr
import pandas as pd
import numpy as np
import pickle

# 1. Load the Model
with open('student_rf_pipeline.pkl', 'rb') as f:
    model = pickle.load(f)
df = pd.read_csv("bangladesh_student_performance.csv")

##################
# 'gender' 'age' 'address' 'famsize' 'Pstatus' 'M_Edu' 'F_Edu' 'M_Job', 'F_Job' 'relationship' 'smoker' 'tuition_fee' 'time_friends' 'ssc_result'
# gender             2
# age                3
# address            2
# famsize            2
# Pstatus            2
# M_Edu              5
# F_Edu              5
# M_Job              5
# F_Job              5
# relationship       2
# smoker             2
# tuition_fee     2003
# time_friends       5
# ssc_result       267
##################

# 2. The Logic Function
def predict_student_performance(gender, age, address, famsize, Pstatus, M_Edu, F_Edu, M_Job, F_Job, relationship, smoker, tuition_fee, time_friends, ssc_result):
    
    # Pack inputs into a DataFrame
    # The column names must match your CSV file exactly
    input_data = pd.DataFrame([[
        gender, age, address, famsize, Pstatus, M_Edu, F_Edu, M_Job, F_Job, relationship, smoker, tuition_fee, time_friends, ssc_result
    ]],
    columns=[
        'gender', 'age', 'address', 'famsize', 'Pstatus', 'M_Edu', 'F_Edu', 'M_Job', 'F_Job', 'relationship', 'smoker', 'tuition_fee', 'time_friends', 'ssc_result'
    ])

    # Predict 
    prediction = model.predict(input_data)[0]

    # Return formatted prediction
    return f"Predicted HSC Result: {np.clip(prediction, 0, 5):.2f}"

# 3. The App Interface
# Defining inputs in a list to keep it clean
inputs = [
    gr.Radio(['M', 'F'], label="Gender"),
    gr.Number(label="Age"),
    gr.Radio(['Urban', 'Rural'], label="Address"),
    gr.Radio(['LE3', 'GT3'], label="Family Size"),
    gr.Radio(['T', 'A'], label="Parental Status"),
    gr.Dropdown(df['M_Edu'].unique().tolist(), label="Mother's Education"),
    gr.Dropdown(df['F_Edu'].unique().tolist(), label="Father's Education"),
    gr.Dropdown(df['M_Job'].unique().tolist(), label="Mother's Job"),
    gr.Dropdown(df['F_Job'].unique().tolist(), label="Father's Job"),
    gr.Radio(['Together', 'Apart'], label="Parents' Relationship"),
    gr.Radio(['yes', 'no'], label="Smoker"),
    gr.Number(label="Tuition Fee"),
    gr.Dropdown(df['time_friends'].unique().tolist(), label="Time with Friends"),
    gr.Number(label="SSC Result")
]

app = gr.Interface(
    fn=predict_student_performance,
    inputs=inputs,
    outputs="text",
    title="Bangladesh Student Performance Predictor",
    description="Predict the HSC result of a student based on various features."
)

# 4. Launch the App
app.launch()