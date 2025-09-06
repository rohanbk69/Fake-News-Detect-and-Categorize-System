import joblib
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import hstack

cv_title=joblib.load('./saved/cv_fake_title.pkl')
cv_text=joblib.load('./saved/cv_fake_text.pkl')
detect=joblib.load('./saved/detect_model.pkl')

cate_title=joblib.load('./saved/cv_catego_title.pkl')
cate_desc=joblib.load('./saved/cv_desc_desc.pkl')
category=joblib.load('./saved/categorize.pkl')

def vectorize(title,text):
  
    Xtitle=cv_title.transform(title)
    Xtext=cv_text.transform(text)
    
    return hstack([Xtitle,Xtext])
    
    
def predict_news(Xinput):
    

    model=detect.predict(Xinput)
    
    return model

def vectorize_1(title,text):
    
    Xtitle=cate_title.transform(title)
    Xtext=cate_desc.transform(text)
    
    return hstack([Xtitle,Xtext])

def categorize(catego_input):
    
    return category.predict(catego_input)