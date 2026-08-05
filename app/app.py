import streamlit as st
import joblib
import pandas as pd
import numpy as np

model= joblib.load('models/dropout_model.pkl')
scaler= joblib.load('models/scaler.pkl')
encoder= joblib.load('models/label_encoder.pkl')

st.set_page_config(page_title="Student Outcome Predictor", layout="wide")
st.title("🎓 Student Dropout / Academic Success Predictor")
st.markdown("All codes match the renumbered values present in dataset.csv.")

with st.expander("👤 Demographics & Application", expanded=True):
    marital_options = {
        'Single': 1,
        'Married': 2,
        'Widower': 3,
        'Divorced': 4,
        'Facto union': 5,
        'Legally separated': 6
    }
    marital_label = st.selectbox('Marital Status', list(marital_options.keys()))
    marital_value = marital_options[marital_label]

    application_mode_options = {
        '1st phase - general contingent': 1,
        'Ordinance No. 612/93': 2,
        '1st phase - special contingent (Azores Island)': 3,
        'Holders of other higher courses': 4,
        'Ordinance No. 854-B/99': 5,
        'International student (bachelor)': 6,
        '1st phase - special contingent (Madeira Island)': 7,
        '2nd phase - general contingent': 8,
        '3rd phase - general contingent': 9,
        'Ordinance No. 533-A/99, item b2) (Different Plan)': 10,
        'Ordinance No. 533-A/99, item b3 (Other Institution)': 11,
        'Over 23 years old': 12,
        'Transfer': 13,
        'Change of course': 14,
        'Technological specialization diploma holders': 15,
        'Change of institution/course': 16,
        'Short cycle diploma holders': 17,
        'Change of institution/course (International)': 18
    }
    application_mode_label= st.selectbox('Application mode', list(application_mode_options.keys()))
    application_mode_value= application_mode_options[application_mode_label]

    application_order= st.number_input(
        'Application order (0 = first choice ... 9 = last)',
        min_value=0, max_value=9, value=1, step=1
    )

    course_options={
        'Biofuel Production Technologies': 1,
        'Animation and Multimedia Design': 2,
        'Social Service (evening attendance)': 3,
        'Agronomy': 4,
        'Communication Design': 5,
        'Veterinary Nursing': 6,
        'Informatics Engineering': 7,
        'Equinculture': 8,
        'Management': 9,
        'Social Service': 10,
        'Tourism': 11,
        'Nursing': 12,
        'Oral Hygiene': 13,
        'Advertising and Marketing Management': 14,
        'Journalism and Communication': 15,
        'Basic Education': 16,
        'Management (evening attendance)': 17
    }
    course_label= st.selectbox('Course', list(course_options.keys()))
    course_value= course_options[course_label]

    daytime_options= {'Daytime': 1, 'Evening': 0}
    daytime_label= st.selectbox('Daytime/evening attendance', list(daytime_options.keys()))
    daytime_value= daytime_options[daytime_label]

    prev_qual_options= {
        'Secondary education': 1,
        "Higher education - bachelor's degree": 2,
        'Higher education - degree': 3,
        "Higher education - master's": 4,
        'Higher education - doctorate': 5,
        'Frequency of higher education': 6,
        '12th year of schooling - not completed': 7,
        '11th year of schooling - not completed': 8,
        'Other - 11th year of schooling': 9,
        '10th year of schooling': 10,
        '10th year of schooling - not completed': 11,
        'Basic education 3rd cycle (9th/10th/11th year) or equiv.': 12,
        'Basic education 2nd cycle (6th/7th/8th year) or equiv.': 13,
        'Technological specialization course': 14,
        'Higher education - degree (1st cycle)': 15,
        'Professional higher technical course': 16,
        "Higher education - master's (2nd cycle)": 17
    }
    prev_qual_label= st.selectbox('Previous qualification', list(prev_qual_options.keys()))
    prev_qual_value= prev_qual_options[prev_qual_label]

with st.expander("👨‍👩‍👧 Family Background"):
    st.caption("Enter the exact integer code from the data dictionary.")

    nationality= st.number_input(
        "Nacionality (code 1-21)",
        min_value=1, max_value=21, value=1, step=1,
        help="1 = Portuguese ... 21 = Colombian"
    )

    mothers_qualification= st.number_input(
        "Mother's qualification (code)",
        min_value=1, max_value=34, value=1, step=1
    )

    fathers_qualification= st.number_input(
        "Father's qualification (code)",
        min_value=1, max_value=34, value=1, step=1
    )

    mothers_occupation= st.number_input(
        "Mother's occupation (code)",
        min_value=1, max_value=46, value=1, step=1
    )

    fathers_occupation= st.number_input(
        "Father's occupation (code)",
        min_value=1, max_value=46, value=1, step=1
    )

with st.expander("💼 Socio-economic & Administrative"):
    binary = {'Yes': 1, 'No': 0}
    displaced_value= binary[st.selectbox('Displaced', list(binary.keys()))]
    special_needs_value= binary[st.selectbox('Educational special needs', list(binary.keys()))]
    debtor_value= binary[st.selectbox('Debtor', list(binary.keys()))]
    tuition_value= binary[st.selectbox('Tuition fees up to date', list(binary.keys()))]
    gender_value= {'Male': 1, 'Female': 0}[st.selectbox('Gender', ['Male', 'Female'])]
    scholarship_value= binary[st.selectbox('Scholarship holder', list(binary.keys()))]
    international_value= binary[st.selectbox('International', list(binary.keys()))]
    age_at_enrollment= st.number_input(
        'Age at enrollment',
        min_value=17, max_value=70, value=20, step=1
    )

with st.expander("📚 1st Semester Curricular Units"):
    cu1_credited= st.number_input('Curricular units 1st sem (credited)', 0, 20, 0, 1)
    cu1_enrolled= st.number_input('Curricular units 1st sem (enrolled)', 0, 25, 6, 1)
    cu1_evaluations= st.number_input('Curricular units 1st sem (evaluations)', 0, 30, 6, 1)
    cu1_approved= st.number_input('Curricular units 1st sem (approved)', 0, 20, 5, 1)
    cu1_grade= st.number_input('Curricular units 1st sem (grade)', 0.0, 20.0, 12.0, 0.1)
    cu1_without_eval= st.number_input('Curricular units 1st sem (without evaluations)', 0, 20, 0, 1)

with st.expander("📈 Macro-economic context"):
    unemployment_rate= st.number_input('Unemployment rate', 0.0, 20.0, 10.0, 0.1)
    inflation_rate= st.number_input('Inflation rate', -5.0, 15.0, 1.0, 0.1)
    gdp= st.number_input('GDP', -10.0, 20.0, 1.0, 0.1)

if st.button("🔮 Predict Outcome", type="primary"):
    feature_dict= {
        'Marital status': marital_value,
        'Application mode': application_mode_value,
        'Application order': application_order,
        'Course': course_value,
        'Daytime/evening attendance': daytime_value,
        'Previous qualification': prev_qual_value,
        'Nacionality': nationality,
        "Mother's qualification": mothers_qualification,
        "Father's qualification": fathers_qualification,
        "Mother's occupation": mothers_occupation,
        "Father's occupation": fathers_occupation,
        'Displaced': displaced_value,
        'Educational special needs': special_needs_value,
        'Debtor': debtor_value,
        'Tuition fees up to date': tuition_value,
        'Gender': gender_value,
        'Scholarship holder': scholarship_value,
        'Age at enrollment': age_at_enrollment,
        'International': international_value,
        'Curricular units 1st sem (credited)': cu1_credited,
        'Curricular units 1st sem (enrolled)': cu1_enrolled,
        'Curricular units 1st sem (evaluations)': cu1_evaluations,
        'Curricular units 1st sem (approved)': cu1_approved,
        'Curricular units 1st sem (grade)': cu1_grade,
        'Curricular units 1st sem (without evaluations)': cu1_without_eval,
        'Unemployment rate': unemployment_rate,
        'Inflation rate': inflation_rate,
        'GDP': gdp
    }

    column_order = [
        'Marital status', 'Application mode', 'Application order', 'Course',
        'Daytime/evening attendance', 'Previous qualification', 'Nacionality',
        "Mother's qualification", "Father's qualification", "Mother's occupation",
        "Father's occupation", 'Displaced', 'Educational special needs', 'Debtor',
        'Tuition fees up to date', 'Gender', 'Scholarship holder', 'Age at enrollment',
        'International', 'Curricular units 1st sem (credited)',
        'Curricular units 1st sem (enrolled)', 'Curricular units 1st sem (evaluations)',
        'Curricular units 1st sem (approved)', 'Curricular units 1st sem (grade)',
        'Curricular units 1st sem (without evaluations)', 'Unemployment rate',
        'Inflation rate', 'GDP'
    ]
  
    input_df= pd.DataFrame([feature_dict])[column_order]
    input_scaled= scaler.transform(input_df)
    pred_encoded= model.predict(input_scaled)[0]
    pred_label= encoder.inverse_transform([pred_encoded])[0]

    st.success(f"*Predicted outcome: {pred_label}*")
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_scaled)[0]
        proba_df = pd.DataFrame({
            'Class': encoder.classes_,
            'Probability': np.round(proba, 4)
        }).sort_values('Probability', ascending=False)
        st.write("Class probabilities:")
        st.dataframe(proba_df, use_container_width=True, hide_index=True)
