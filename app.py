# ==========================================================
# Customer Segmentation & Purchase Prediction Dashboard
# ==========================================================

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# ----------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation & Purchase Prediction",
    page_icon="📊",
    layout="wide"
)

# ----------------------------------------------------------
# Title
# ----------------------------------------------------------

st.title("📊 Customer Segmentation & Purchase Prediction")
st.markdown(
    "### Comparative Analysis of Supervised and Unsupervised Machine Learning"
)

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("dataset/cleaned_online_shoppers.csv")

data = load_data()

# ----------------------------------------------------------
# Load Models
# ----------------------------------------------------------

@st.cache_resource
def load_models():

    models = {}

    try:
        models["Logistic Regression"] = joblib.load(
            "models/logistic_regression.pkl"
        )
    except:
        pass

    try:
        models["Decision Tree"] = joblib.load(
            "models/decision_tree.pkl"
        )
    except:
        pass

    try:
        models["Random Forest"] = joblib.load(
            "models/random_forest.pkl"
        )
    except:
        pass

    try:
        models["XGBoost"] = joblib.load(
            "models/xgboost.pkl"
        )
    except:
        pass

    try:
        models["Scaler"] = joblib.load(
            "models/scaler.pkl"
        )
    except:
        pass

    return models

models = load_models()

# ----------------------------------------------------------
# Sidebar
# ----------------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(

    "Select Page",

    [

        "🏠 Home",

        "📂 Dataset",

        "📊 EDA",

        "🤖 Supervised Learning",

        "👥 Unsupervised Learning",

        "🔮 Purchase Prediction",

        "📈 Model Comparison",

        "ℹ About"

    ]

)

# ==========================================================
# HOME PAGE
# ==========================================================

if page == "🏠 Home":

    st.header("Project Overview")

    st.write("""

This project compares

✅ Supervised Machine Learning

and

✅ Unsupervised Machine Learning

using the Online Shoppers Purchasing Intention Dataset.

The project predicts

• Customer Purchase Behaviour

and performs

• Customer Segmentation.

""")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        data.shape[0]
    )

    col2.metric(
        "Columns",
        data.shape[1]
    )

    col3.metric(
        "Algorithms",
        "7"
    )

    st.markdown("---")

    st.subheader("Algorithms Used")

    st.write("### Supervised Learning")

    st.write("""
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
""")

    st.write("### Unsupervised Learning")

    st.write("""
- KMeans
- DBSCAN
- Hierarchical Clustering
""")

    st.markdown("---")

    st.success("Project Loaded Successfully!")

# ==========================================================
# DATASET PAGE
# ==========================================================

elif page == "📂 Dataset":

    st.header("Dataset")

    st.dataframe(data)

    st.markdown("---")

    st.subheader("Dataset Information")

    info = pd.DataFrame({

        "Property":[

            "Rows",

            "Columns",

            "Missing Values"

        ],

        "Value":[

            data.shape[0],

            data.shape[1],

            data.isnull().sum().sum()

        ]

    })

    st.table(info)

    st.markdown("---")

    st.subheader("Column Names")

    st.write(list(data.columns))

    st.markdown("---")

    st.subheader("Statistical Summary")

    st.dataframe(data.describe())

# ==========================================================
# Remaining Pages will be added in Part 2
# ==========================================================
# ==========================================================
# EDA PAGE
# ==========================================================

elif page == "📊 EDA":

    st.header("Exploratory Data Analysis")

    st.subheader("Revenue Distribution")

    revenue = data["Revenue"].value_counts().reset_index()
    revenue.columns = ["Revenue", "Count"]

    fig = px.pie(
        revenue,
        names="Revenue",
        values="Count",
        title="Purchase Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------

    st.subheader("Visitor Type Distribution")

    fig = px.histogram(
        data,
        x="VisitorType",
        title="Visitor Types"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------

    st.subheader("Month Distribution")

    fig = px.histogram(
        data,
        x="Month",
        title="Monthly Visits"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------

    st.subheader("Bounce Rate Distribution")

    fig = px.histogram(
        data,
        x="BounceRates",
        nbins=30,
        title="Bounce Rate"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------

    st.subheader("Exit Rate Distribution")

    fig = px.histogram(
        data,
        x="ExitRates",
        nbins=30,
        title="Exit Rate"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------

    st.subheader("Page Value Distribution")

    fig = px.histogram(
        data,
        x="PageValues",
        nbins=30,
        title="Page Values"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------

    st.subheader("Correlation Heatmap")

    corr = data.corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="Viridis",
        aspect="auto"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================================
# SUPERVISED LEARNING PAGE
# ==========================================================

elif page == "🤖 Supervised Learning":

    st.header("Supervised Learning Results")

    if os.path.exists("outputs/supervised_results.csv"):

        results = pd.read_csv(
            "outputs/supervised_results.csv"
        )

        st.subheader("Comparison Table")

        st.dataframe(results)

        # -------------------------------------

        st.subheader("Accuracy Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="Accuracy",
            color="Model",
            text="Accuracy"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------------

        st.subheader("Precision Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="Precision",
            color="Model",
            text="Precision"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------------

        st.subheader("Recall Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="Recall",
            color="Model",
            text="Recall"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------------

        st.subheader("F1 Score Comparison")

        fig = px.bar(
            results,
            x="Model",
            y="F1 Score",
            color="Model",
            text="F1 Score"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------------

        best = results.sort_values(
            by="Accuracy",
            ascending=False
        ).iloc[0]

        st.success(
            f"🏆 Best Model : {best['Model']} "
            f"(Accuracy = {best['Accuracy']:.4f})"
        )

    else:

        st.warning(
            "Run train_supervised.py first."
        )

# ==========================================================
# Part 3 Starts Here
# ==========================================================
# ==========================================================
# UNSUPERVISED LEARNING PAGE
# ==========================================================

elif page == "👥 Unsupervised Learning":

    st.header("Customer Segmentation")

    if os.path.exists("outputs/unsupervised_results.csv"):

        results = pd.read_csv(
            "outputs/unsupervised_results.csv"
        )

        st.subheader("Algorithm Comparison")

        st.dataframe(results)

        # -----------------------------------
        # Silhouette Score
        # -----------------------------------

        fig = px.bar(
            results,
            x="Algorithm",
            y="Silhouette Score",
            color="Algorithm",
            text="Silhouette Score",
            title="Silhouette Score Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------------------
        # Davies Bouldin
        # -----------------------------------

        fig = px.bar(
            results,
            x="Algorithm",
            y="Davies Bouldin",
            color="Algorithm",
            text="Davies Bouldin",
            title="Davies Bouldin Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------------------
        # Calinski
        # -----------------------------------

        fig = px.bar(
            results,
            x="Algorithm",
            y="Calinski Harabasz",
            color="Algorithm",
            text="Calinski Harabasz",
            title="Calinski Harabasz Comparison"
        )

        st.plotly_chart(fig, use_container_width=True)

        # -----------------------------------
        # Best Algorithm
        # -----------------------------------

        best = results.sort_values(
            by="Silhouette Score",
            ascending=False
        ).iloc[0]

        st.success(
            f"Best Clustering Algorithm : {best['Algorithm']}"
        )

    else:

        st.warning("Run train_unsupervised.py first.")

    st.markdown("---")

    st.subheader("Generated Cluster Images")

    if os.path.exists("outputs/elbow_method.png"):
        st.image(
            "outputs/elbow_method.png",
            caption="Elbow Method"
        )

    if os.path.exists("outputs/kmeans_clusters.png"):
        st.image(
            "outputs/kmeans_clusters.png",
            caption="KMeans Clusters"
        )

    if os.path.exists("outputs/dbscan_clusters.png"):
        st.image(
            "outputs/dbscan_clusters.png",
            caption="DBSCAN Clusters"
        )

    if os.path.exists("outputs/hierarchical_clusters.png"):
        st.image(
            "outputs/hierarchical_clusters.png",
            caption="Hierarchical Clusters"
        )

    # -----------------------------------

    if os.path.exists("outputs/customer_segments.csv"):

        st.subheader("Customer Segments")

        segments = pd.read_csv(
            "outputs/customer_segments.csv"
        )

        st.dataframe(segments.head(20))

# ==========================================================
# PURCHASE PREDICTION PAGE
# ==========================================================

elif page == "🔮 Purchase Prediction":

    st.header("Predict Customer Purchase")

    st.write("Enter customer information")

    administrative = st.number_input(
        "Administrative", 0, 30, 2
    )

    admin_duration = st.number_input(
        "Administrative Duration",
        0.0,
        500.0,
        10.0
    )

    informational = st.number_input(
        "Informational",
        0,
        20,
        1
    )

    info_duration = st.number_input(
        "Informational Duration",
        0.0,
        500.0,
        5.0
    )

    product_related = st.number_input(
        "Product Related",
        1,
        800,
        50
    )

    product_duration = st.number_input(
        "Product Related Duration",
        1.0,
        7000.0,
        800.0
    )

    bounce = st.number_input(
        "Bounce Rate",
        0.0,
        1.0,
        0.02
    )

    exit_rate = st.number_input(
        "Exit Rate",
        0.0,
        1.0,
        0.04
    )

    page_values = st.number_input(
        "Page Values",
        0.0,
        400.0,
        0.0
    )

    special_day = st.slider(
        "Special Day",
        0.0,
        1.0,
        0.0
    )

    month = st.number_input(
        "Month",
        0,
        11,
        5
    )

    operating = st.number_input(
        "Operating System",
        1,
        8,
        2
    )

    browser = st.number_input(
        "Browser",
        1,
        13,
        2
    )

    region = st.number_input(
        "Region",
        1,
        9,
        1
    )

    traffic = st.number_input(
        "Traffic Type",
        1,
        20,
        2
    )

    visitor = st.number_input(
        "Visitor Type",
        0,
        2,
        1
    )

    weekend = st.number_input(
        "Weekend",
        0,
        1,
        0
    )

    if st.button("Predict"):

        if "Random Forest" not in models:

            st.error(
                "Random Forest model not found."
            )

        else:

            values = [[

                administrative,
                admin_duration,
                informational,
                info_duration,
                product_related,
                product_duration,
                bounce,
                exit_rate,
                page_values,
                special_day,
                month,
                operating,
                browser,
                region,
                traffic,
                visitor,
                weekend

            ]]

            scaler = models["Scaler"]

            values = scaler.transform(values)

            prediction = models["Random Forest"].predict(values)

            if prediction[0] == 1:

                st.success(
                    "Customer is likely to Purchase."
                )

            else:

                st.error(
                    "Customer is NOT likely to Purchase."
                )

# ==========================================================
# PART 4 STARTS HERE
# ==========================================================
# ==========================================================
# MODEL COMPARISON PAGE
# ==========================================================

elif page == "📈 Model Comparison":

    st.header("Final Model Comparison")

    col1, col2 = st.columns(2)

    # ---------------- Supervised ----------------

    with col1:

        st.subheader("Supervised Learning")

        if os.path.exists("outputs/supervised_results.csv"):

            supervised = pd.read_csv(
                "outputs/supervised_results.csv"
            )

            st.dataframe(supervised)

            best_supervised = supervised.sort_values(
                by="Accuracy",
                ascending=False
            ).iloc[0]

            st.success(
                f"""
Best Model

🏆 {best_supervised['Model']}

Accuracy = {best_supervised['Accuracy']:.4f}
"""
            )

        else:

            st.warning(
                "Run train_supervised.py"
            )

    # ---------------- Unsupervised ----------------

    with col2:

        st.subheader("Unsupervised Learning")

        if os.path.exists("outputs/unsupervised_results.csv"):

            unsupervised = pd.read_csv(
                "outputs/unsupervised_results.csv"
            )

            st.dataframe(unsupervised)

            best_unsupervised = unsupervised.sort_values(
                by="Silhouette Score",
                ascending=False
            ).iloc[0]

            st.success(
                f"""
Best Algorithm

🏆 {best_unsupervised['Algorithm']}

Silhouette = {best_unsupervised['Silhouette Score']:.4f}
"""
            )

        else:

            st.warning(
                "Run train_unsupervised.py"
            )

    st.markdown("---")

    st.subheader("Project Summary")

    summary = pd.DataFrame({

        "Category":[

            "Dataset",

            "Rows",

            "Features",

            "Supervised Algorithms",

            "Unsupervised Algorithms"

        ],

        "Value":[

            "Online Shoppers Purchasing Intention",

            data.shape[0],

            data.shape[1]-1,

            4,

            3

        ]

    })

    st.table(summary)

# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ About":

    st.header("About This Project")

    st.markdown("""
## Customer Segmentation and Purchase Prediction

This project demonstrates a comparative study of

- Supervised Machine Learning
- Unsupervised Machine Learning

using the Online Shoppers Purchasing Intention Dataset.

### Supervised Algorithms

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

### Unsupervised Algorithms

- KMeans
- DBSCAN
- Hierarchical Clustering

### Python Libraries

- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- Joblib

### Features

✔ Customer Purchase Prediction

✔ Customer Segmentation

✔ PCA Visualization

✔ Model Comparison

✔ Interactive Dashboard

✔ Feature Scaling

✔ Performance Metrics

✔ CSV Export

✔ Model Saving

""")

    st.markdown("---")

    st.info(
        """
Final Year B.Tech Computer Science Engineering Project

Topic:

Customer Segmentation and Purchase Prediction using
Supervised and Unsupervised Machine Learning
"""
    )

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
"""
<div style='text-align:center'>

Developed using ❤️ Python, Streamlit, Scikit-Learn and Plotly

</div>
""",
unsafe_allow_html=True
)