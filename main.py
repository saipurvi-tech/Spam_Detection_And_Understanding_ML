#importing all the necessary libraries. 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
#MultinomialNB is an algorith that is used tp classify the data, here we are using it to clasify into 'Spam' and 'Not Spam'
import streamlit as st

#Importing the csv file.
data = pd.read_csv("spam.csv", encoding="latin-1")

#Cleaning the Dataset. 
data = data[['v1', 'v2']].copy()  #dropping uncessary columns. 
data = data.rename(columns={'v1':'Category'}).copy()  #renameing 'v1' to 'Category'.
data = data.rename(columns={'v2':'Messages'}).copy()  #renaming 'v2' to 'Messages'.
data.drop_duplicates(inplace = True)  #dropping the duplicate values, if present.
data['Category'] = data['Category'].replace(['ham','spam'],['Not Spam', 'Spam'])  #renaming 'ham' to 'Not Spam' and 'spam' to 'Spam'. 

mess = data['Messages']  #'Messages' is our Input Dataset 
cate = data['Category']  #'Category' is our Output Dataset 

#Splitting the dataset to 80% train data and 20% to testing dataset.
(mess_train, mess_test, cate_train, cate_test) = train_test_split(mess, cate, test_size=0.2) 

#Convertinf the string to numeric data so that we can train our model. 
cv = CountVectorizer(stop_words='english')  #Eliminating the words liek 'a', 'the', etc 
features = cv.fit_transform(mess_train)  #Convering to numeric type

#Creating the Model and using the algorithms from scikit learn
model = MultinomialNB()
model.fit(features, cate_train)  #Training our model

#Testing our Model!
features_test = cv.transform(mess_test)

#Predicting the data in realtime 
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

#Creating the web page. 
st.header('Spam Detection')
input_message = st.text_input("Enter your input message here...")
if st.button('Check it'):
    output_message = predict(input_message)
    st.markdown(output_message)