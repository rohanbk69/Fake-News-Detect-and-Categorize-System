import streamlit as st

from model import vectorize,predict_news,vectorize_1,categorize

st.set_page_config(page_title='Fake News Detection and Categorization System')
st.title('Fake News Detection and Categorization System')

title=st.text_input('Enter Title of News')

text=st.text_area('Write the Description of the News')



if st.button('Predict'):
    
    if title and text:
        
        Xinput=vectorize([title],[text])
         
        result=predict_news(Xinput)
        
        if result[0]=='positive':
            st.balloons()
            st.success(f'Prediction: {result[0]}')
            
        else:
            st.warning('Fake News')
            
            
if st.button('Category'):
    catego_input=vectorize_1([title],[text])
    categorized=categorize(catego_input)
    
    if title and text:
        st.success(f'Categorized: {categorized[0]}')
        
        
        



