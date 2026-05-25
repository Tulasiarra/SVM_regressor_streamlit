import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import(
mean_absolute_error,
mean_squared_error,
r2_score
)

st.set_page_config(
page_title="SVM Regression",
page_icon="🏠",
layout="wide"
)

# CSS

st.markdown("""

<style>

[data-testid="stSidebar"]{
background-color:#222831;
}

[data-testid="stSidebar"] *{
color:white;
}

.main-title{

background:linear-gradient(
90deg,
#4A00E0,
#8E2DE2
);

padding:25px;
border-radius:15px;
text-align:center;
color:white;
margin-bottom:25px;

}

.prediction-box{

background:#f0f2f6;
padding:20px;
border-radius:15px;
text-align:center;
font-size:28px;
font-weight:bold;

}

</style>

""",
unsafe_allow_html=True)

st.markdown("""

<div class='main-title'>

<h1>🏠 SVM Regression</h1>

<h3>California House Price Prediction</h3>

</div>

""",
unsafe_allow_html=True)

model=pickle.load(open("model.pkl","rb"))
scaler=pickle.load(open("scaler.pkl","rb"))

housing=fetch_california_housing()

df=pd.DataFrame(
housing.data,
columns=housing.feature_names
)

df["Price"]=housing.target

page=st.sidebar.radio(
"",
[
"🏠 Dashboard",
"📊 EDA",
"📈 Model Evaluation",
"🔍 Prediction"
]
)

if page=="🏠 Dashboard":

    c1,c2,c3,c4=st.columns(4)

    c1.metric("Rows",df.shape[0])
    c2.metric("Columns",df.shape[1])
    c3.metric("Features",len(df.columns)-1)
    c4.metric("Target","Price")

    st.dataframe(
    df.head()
    )

elif page=="📊 EDA":

    tab1,tab2=st.tabs(
    [
    "Distribution",
    "Correlation"
    ]
    )

    with tab1:

        feature=st.selectbox(
        "Select Feature",
        housing.feature_names
        )

        fig,ax=plt.subplots()

        ax.hist(
        df[feature],
        bins=30
        )

        st.pyplot(fig)

    with tab2:

        corr=df.corr()

        fig,ax=plt.subplots(
        figsize=(10,8)
        )

        c=ax.imshow(corr)

        plt.colorbar(c)

        plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
        )

        plt.yticks(
        range(len(corr.columns)),
        corr.columns
        )

        st.pyplot(fig)

elif page=="📈 Model Evaluation":

    X=df.drop(
    "Price",
    axis=1
    )

    y=df["Price"]

    X_train,X_test,y_train,y_test=(
    train_test_split(
    X,
    y,
    test_size=.2,
    random_state=42
    )
    )

    X_test=scaler.transform(X_test)

    pred=model.predict(X_test)

    mae=mean_absolute_error(y_test,pred)
    mse=mean_squared_error(y_test,pred)
    rmse=np.sqrt(mse)
    r2=r2_score(y_test,pred)

    c1,c2,c3,c4=st.columns(4)

    c1.metric("MAE",f"{mae:.3f}")
    c2.metric("MSE",f"{mse:.3f}")
    c3.metric("RMSE",f"{rmse:.3f}")
    c4.metric("R²",f"{r2:.3f}")

elif page=="🔍 Prediction":

    values=[]

    cols=st.columns(2)

    for i,feature in enumerate(
    housing.feature_names
    ):

        with cols[i%2]:

            value=st.number_input(
            feature,
            value=float(
            df[feature].mean()
            )
            )

            values.append(value)

    if st.button(
    "Predict Price"
    ):

        arr=np.array(
        values
        ).reshape(1,-1)

        arr=scaler.transform(arr)

        pred=model.predict(arr)

        st.markdown(
f"""
<div class='prediction-box'>
Predicted Price: ${pred[0]:.2f}
</div>
""",
unsafe_allow_html=True
)

        st.balloons()