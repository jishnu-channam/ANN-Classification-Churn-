import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import pandas as pd
import numpy as np
import streamlit as st 
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

# load the trained model 

model= tf.keras.models.load_model('model.h5')

# load the encoders and scaler
with open('labeL_encoder_gender.pkl', 'rb') as file: 
    label_encoder_gender= pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file: 
    label_encoder_geo= pickle.load(file)

with open('scaler.pkl', 'rb') as file: 
    scaler= pickle.load(file)


## streamlit app 

st.title('Customer Churn Prediction')

# user input
credit_score = st.number_input('Credit Score')
geography = st.selectbox('Geography', label_encoder_geo.categories_[0])
gender= st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
tenure = st.slider('Tenure', 0, 10)
balance = st.number_input('Balance')
num_of_products = st.slider('NumOfProducts', 1, 4)
has_cr_card = st.selectbox('HasCrCard', [0, 1])
is_active_member = st.selectbox('IsActiveMember', [0, 1])
estimated_salary = st.number_input('EstimatedSalary')

# Prepare the input data

input_data = ({
    'CreditScore': [credit_score], 
    'Geography': [geography],
    'Gender': [gender], 
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

geo_encoded= label_encoder_geo.transform([[input_data['Geography'][0]]])

geo_encoded_df= pd.DataFrame(geo_encoded, columns= label_encoder_geo.get_feature_names_out())

input_df= pd.DataFrame(input_data)

input_df= pd.concat([input_df, geo_encoded_df], axis= 1)

input_df.drop(columns= ['Geography'], inplace= True)

input_df['Gender'] = label_encoder_gender.transform(input_df['Gender'])

input_scaled= scaler.transform(input_df)

prediction= model.predict(input_scaled)

prediction_proba= prediction[0][0]

st.write(f'Churn Probability: {prediction_proba:.2f}')

if prediction_proba > 0.5: 
    st.write('The customer is likely to churn.')

else:
    st.write('The customer is not likely to churn.')