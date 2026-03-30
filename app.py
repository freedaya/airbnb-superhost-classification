import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np
from sklearn.metrics import confusion_matrix

import joblib

st.set_page_config(
    page_title='Airbnb Superhost Portfolio',
    page_icon='🏢',
    layout='wide',
    initial_sidebar_state='expanded'
)
@st.cache_data
def load_train():
    return pd.read_csv("data/df_train.csv")

@st.cache_data
def load_test():
    return pd.read_csv("data/df_test.csv")

@st.cache_data
def load_raw():
    return pd.read_csv("data/df_raw.csv")

@st.cache_data
def load_raw_train():
    return pd.read_csv("data/df_train_raw.csv")

@st.cache_data
def load_raw_test():
    return pd.read_csv("data/df_test_raw.csv")

@st.cache_data
def load_rawest():
    return pd.read_csv("data/df_rawest.csv")

df_train = load_train()
df_test = load_test()

df_raw = load_raw()

df_raw_train = load_raw_train()
df_raw_test = load_raw_test()

df_rawest = load_rawest()
df = pd.concat([df_train, df_test], axis=0).reset_index(drop=True)

X_train = df_raw_train.drop(columns=["host_is_superhost"]).copy()
y_train = df_raw_train["host_is_superhost"].copy()

X_test = df_raw_test.drop(columns=["host_is_superhost"]).copy()
y_test = df_raw_test["host_is_superhost"].copy()

X_train_cleaned = df_train.drop(columns=["host_is_superhost"]).copy()
X_test_cleaned = df_test.drop(columns=["host_is_superhost"]).copy()

X_test_sample = X_test_cleaned.copy().reset_index(drop=True)

st.sidebar.header("📌 Navigation")
pages = st.sidebar.radio(
    "Select Page:",
    [
        "Project Overview",
        "Exploratory Data Analysis",
        "Superhost Prediction Model & Evaluation"
    ]
)

if pages == "Project Overview":
    st.title("🏡 Airbnb Superhost Classification Analysis")

    st.markdown(
    """
    <div style="text-align: justify;">
        <p>
        This project focuses on the <b>short-term rental industry</b>, specifically listings on the Airbnb platform located in New York City.
        On Airbnb, hosts can obtain a <b>Superhost status</b>, which is awarded to hosts who consistently provide
        excellent service and maintain high guest satisfaction. Superhosts typically gain higher visibility,
        increased booking rates, and stronger trust from guests.
        </p>
        <p>
        The main objective of this project is to build a <b>machine learning model that can classify whether a host
        is likely to become a Superhost</b> based on listing characteristics, host behavior, and location-related
        attributes. Understanding these factors can help identify patterns associated with high-quality hosting
        performance.
        </p>
        <p>
        From a business perspective, identifying these patterns is valuable because it allows platforms like Airbnb
        to <b>encourage better host practices</b>, improve overall service quality, and strengthen the trust
        ecosystem between guests and hosts. The final model aims to provide insights into the key factors that
        influence Superhost status and demonstrate how machine learning can support decision-making in
        the sharing economy.
        </p>
    </div>
    """,
    unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    total_listing = df.shape[0]
    superhost = df[df['host_is_superhost'] == 1].shape[0]
    non_superhost = df[df['host_is_superhost'] == 0].shape[0]
    superhost_rate = superhost / total_listing * 100

    with col1:
        with st.container(border=True):
            st.metric("Total Listings", f"{total_listing:,}")

    with col2:
        with st.container(border=True):
            st.metric("Superhosts", f"{superhost:,}")

    with col3:
        with st.container(border=True):
            st.metric("Non-Superhosts", f"{non_superhost:,}")

    with col4:
        with st.container(border=True):
            st.metric("Superhost Rate", f"{superhost_rate:.2f}%")
    

    dataset_overview = pd.DataFrame({
    "Column Name": ["host_response_rate", "host_identity_verified","host_verifications_count","host_tenure_days","accommodates",
        "bathrooms","bedrooms","beds","minimum_nights","maximum_nights","availability_365","number_of_reviews","review_scores_rating",
        "amenities_count","instant_bookable","latitude","longitude","neighbourhood_group_cleansed"],
    
    "Description": ["Host response rate to guest inquiries","Whether the host identity is verified",
        "Number of host verifications","Length of time host has been active","Maximum number of guests allowed","Number of bathrooms",
        "Number of bedrooms","Number of beds available","Minimum nights per booking","Maximum nights per booking","Number of days listing is available in a year",
        "Total number of reviews received","Average rating score from guests","Number of amenities offered","Whether instant booking is enabled",
        "Geographic latitude of the listing","Geographic longitude of the listing","Location grouping of the listing"],
    
    "Type": ["Behavioral","Host Attribute","Host Attribute","Host Attribute","Structural","Structural","Structural","Structural",
             "Structural","Structural","Behavioral","Behavioral","Behavioral","Structural","Behavioral","Location","Location","Location"]
    })

    with st.container(border=True):
        col1, col2 = st.columns([1.5, 1])

        with col1:
            st.markdown("### 📊 Dataset Overview")
            st.dataframe(dataset_overview, use_container_width=True,hide_index=True,height=450)
        
        with col2:
            st.markdown("### 💡 Superhost Top Key Features")

            st.markdown("""
            <div style="text-align: justify;">

            - **host_response_rate** (🔺 Increase Superhost Probability)  
            Host response rate is the percentage of guest inquiries that a host replies to.
            Higher response rates indicate more active and reliable communication with guests.

            - **review_scores_rating** (🔺 Increase Superhost Probability)  
            Review scores rating is the overall average rating given by guests after their stay.
            Higher ratings reflect greater guest satisfaction and consistently positive experiences.

            - **amenities_count** (🔺 Increase Superhost Probability)  
            Amenities count represents the total number of facilities provided in a listing.
            Listings with more amenities tend to offer greater comfort and convenience for guests.

            - **number_of_reviews** (🔺 Increase Superhost Probability)  
            Number of reviews refers to how many guests have left feedback for a listing.
            A higher number of reviews usually indicates stronger booking activity and engagement.

            - **maximum_nights** (🔻 Decrease Superhost Probability)  
            The maximum number of nights a guest is allowed to book in one stay.
            Allowing very long stays may reduce booking turnover and guest interaction.

            </div>
            """, unsafe_allow_html=True)

    with st.expander("Full Dataset Preview:"):
        st.markdown("### 📈 Dataset Preview")
        num_rows_to_display = st.slider(
            "Number of Rows Shown:",
            min_value = 10,
            max_value = 1000,
            value = 50, 
            step = 10
        )
        st.markdown("The table below displays a preprocessed dataset. Irrelevant variables have been removed, but further categorical data handling has not yet been applied.")
        st.dataframe(df_rawest.sample(num_rows_to_display).set_index("host_id"))

        st.markdown("### 🔢 Numerical Descriptive Statistics")
        st.dataframe(df_rawest.drop(columns="host_id").describe())

        st.markdown("### 🔡 Categorical Descriptive Statistics")
        st.dataframe(df_rawest.select_dtypes(include="object").describe())



elif pages == "Exploratory Data Analysis":

    st.title("🔍 Exploratory Data Analysis")
    st.markdown(
    """
    <div style="text-align: justify;">
        <p>
       The charts below illustrate the distribution of Superhost status across several categorical variables.
        </p>
    </div>
    """,
    unsafe_allow_html=True
    )

    

    counts = df["host_is_superhost"].value_counts()
    total = counts.sum()

    labels = ["Non-Superhost", "Superhost"]

    fig_pie = px.pie(values=counts,names=labels,hole=0.35)

    fig_pie.update_traces(textinfo="percent+label+value")
    fig_pie.update_layout(hovermode=False, font=dict(size=18),showlegend=False,width=400,height=460,margin=dict(t=5, b=5))
    fig_pie.update_yaxes(showticklabels=False,title_text=None)

    df_host = df_rawest.groupby("host_id", as_index=False)["host_is_superhost"].max()

    counts_host = df_host["host_is_superhost"].value_counts()

    labels = ["Non-Superhost", "Superhost"]

    fig_pie_host = px.pie(
        values=counts_host,
        names=labels,
        hole=0.35
    )

    fig_pie_host.update_traces(textinfo="percent+label+value")

    fig_pie_host.update_layout(
        hovermode=False,
        font=dict(size=18),
        showlegend=False,
        width=400,
        height=460,
        margin=dict(t=5, b=5)
    )

    with st.container(border=True):
        col1, col2 = st.columns([1,1])
        with col1:
            st.markdown("#### 📋 Overall Superhost Proportion by Total Listings")
            st.plotly_chart(fig_pie, use_container_width=True)
            st.markdown("#### 🧠 Insight")
            st.markdown(
            """
            <div style="text-align: justify;">
            <p>
            The overall proportion indicates a class imbalance between Superhosts and non-Superhosts, with only about 19% of hosts classified as Superhosts.
            However, it is important to note that this figure is based on unaggregated listing-level data,
            meaning the same host may be counted multiple times if they have multiple listings.
            </p>
            </div>
            """,
            unsafe_allow_html=True
            )

        with col2:
            st.markdown("#### 👥 Superhost Proportion by Host ID")
            st.plotly_chart(fig_pie_host, use_container_width=True)
            st.markdown("#### 🧠 Insight")
            st.markdown(
            """
            <div style="text-align: justify;">
            <p>
            The proportion is aggregated by host_id instead of listings. 
            The superhost rate drops to 16%, indicating that hosts with very large numbers of listings (100–1000) 
            are typically not superhosts. At the listing level, 
            these hosts can skew the overall proportion due to their large listing volume.
            </p>
            </div>
            """,
            unsafe_allow_html=True
            )

    with st.container(border=True):
        st.markdown("### ⚠️ **Note:** The following categorical distributions from here are based on the raw dataset before preprocessing.")
    
    def plot_superhost_categorical(df, col):

        ct_count = pd.crosstab(df[col], df["host_is_superhost"])

        ct_count["total"] = ct_count.sum(axis=1)
        ct_count = ct_count.sort_values("total", ascending=False)

        order = ct_count.index
        ct_count = ct_count.drop(columns="total")

        ct_percentage = ct_count.div(ct_count.sum(axis=1), axis=0) * 100

        ct_plot = ct_percentage.reset_index().melt(
            id_vars=col,
            var_name="host_is_superhost",
            value_name="percentage"
        )

        ct_count_melt = ct_count.reset_index().melt(
            id_vars=col,
            var_name="host_is_superhost",
            value_name="count"
        )

        ct_plot["count"] = ct_count_melt["count"]

        fig = px.bar(
            ct_plot,
            y=col,
            x="percentage",
            color="host_is_superhost",
            orientation="h",
            text=ct_plot.apply(lambda r: f"{r['percentage']:.1f}% ({int(r['count'])})", axis=1)
        )

        fig.update_layout(
            title=f"Superhost Rate by {col}",
            xaxis_title="",
            yaxis_title="",
            height=500
        )
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=order
        )
        return fig


    def plot_superhost_top5(df, col):

        top5 = df[col].value_counts().nlargest(5).index
        df_top = df[df[col].isin(top5)]

        ct_count = pd.crosstab(df_top[col], df_top["host_is_superhost"])

        ct_count["total"] = ct_count.sum(axis=1)
        ct_count = ct_count.sort_values("total", ascending=False)

        order = ct_count.index
        ct_count = ct_count.drop(columns="total")

        ct_percentage = ct_count.div(ct_count.sum(axis=1), axis=0) * 100

        ct_plot = ct_percentage.reset_index().melt(
            id_vars=col,
            var_name="host_is_superhost",
            value_name="percentage"
        )

        ct_count_melt = ct_count.reset_index().melt(
            id_vars=col,
            var_name="host_is_superhost",
            value_name="count"
        )

        ct_plot["count"] = ct_count_melt["count"]

        fig = px.bar(
            ct_plot,
            y=col,
            x="percentage",
            color="host_is_superhost",
            orientation="h",
            text=ct_plot.apply(lambda r: f"{r['percentage']:.1f}% ({int(r['count'])})", axis=1)
        )

        fig.update_layout(
            title=f"Top 5 {col}",
            xaxis_title="",
            yaxis_title="",
            height=500
        )
        fig.update_yaxes(
            categoryorder="array",
            categoryarray=order
        )
        return fig

    with st.container(border=True):
        st.markdown("#### 🧑 Superhost Proportion & Distribution by Behavioral Factors")
        tab1, tab2, tab3 = st.tabs(["Superhost Rate by Host Response Time", "Superhost Rate by Instant Bookable Status", "Superhost Rate by Host Identity Verified Status"])
        with tab1:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_categorical(df_rawest, "host_response_time")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,120]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The proportion shows that hosts with shorter response times tend to have a higher superhost rate, 
                reaching around 35%, which is higher than the overall average. 
                However, the largest category of response time is "no response," 
                which has only about a 1% superhost rate. Because this category dominates the distribution, 
                it significantly lowers the overall superhost proportion, resulting in an overall rate of around 19%.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )

        with tab2:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_categorical(df_rawest, "instant_bookable")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,120]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The superhost rate does not differ significantly between listings that are instant bookable and those that are not.
                Another point to note is that the number of hosts with instant booking enabled is roughly four times lower than those without instant booking,
                meaning that the majority of hosts still prefer manual booking approval.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )
        
        with tab3:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_categorical(df_rawest, "host_identity_verified")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,120]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                Although non-verified hosts exhibit a much lower superhost rate (4.5%) compared to verified hosts (19.2%), 
                the number of non-verified hosts is significantly smaller (fewer than 1,000) than verified hosts. 
                Therefore, their impact on the overall superhost proportion is minimal as it remains around 19%.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )




        st.markdown("#### 🏨 Superhost Proportion & Distribution by Structural Factors")
        tab1, tab2 = st.tabs(["Superhost Rate by Listing Room Type", "Superhost Rate by Top 5 Listing Property Type"])
        with tab1:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_categorical(df_rawest, "room_type")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,120]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The proportion of listings by room type shows that although there are four room type categories, the vast majority of listings are either Entire home/apt or Private room, 
                each with more than 15,000 listings out of around 36,000 total observations. 
                Both categories have a similar superhost rate of about 19%. While Hotel room has a significantly lower superhost rate (0.6%) and Shared room has a higher rate (24%), 
                their counts are relatively small, meaning they have little influence on the overall distribution.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )

        with tab2:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_top5(df_rawest, "property_type")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,125]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The property type variable provides a more detailed breakdown of room types, containing 74 categories. 
                To maintain readability, only the top five categories by listing count are shown in the bar chart. 
                Consistent with the previous room type analysis, listings are still dominated by entire homes/apartments and private rooms. 
                The most common property type is entire rental unit with around 15,000 listings and a superhost rate of 16.6%.
                </p>
                <p>
                For private rooms, the two main categories are private room in rental unit and private room in home. 
                While private rooms in homes show a higher superhost rate (32.5%) compared to private rooms in rental units (14.1%), 
                the latter has about three times more listings. Because the largest categories have superhost rates close to the overall average,
                the overall proportion remains around 19%.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )



        st.markdown("#### 📍 Superhost Proportion & Distribution by Location Factors")
        tab1, tab2 = st.tabs(["Superhost Rate by Property Location (Borough)", "Superhost Rate by Top 5 Property Location (Neighbourhood)"])
        with tab1:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_categorical(df_rawest, "neighbourhood_group_cleansed")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,120]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                Manhattan and Brooklyn account for the majority of property locations in New York, 
                which is consistent with their high population density. Although Manhattan has the highest number of listings, 
                it has the lowest superhost rate at 15.2%, compared to Brooklyn (21%) and Queens (23.3%). While some areas show higher superhost rates, 
                such as Staten Island (32.1%), their listing counts are relatively small. Because Manhattan represents around 40–50% of all listings, 
                its lower rate pulls the overall superhost proportion down to around 19%.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )

        with tab2:
            col1, col2 = st.columns([1.5,1])
            with col1:
                with st.container(border=True):
                    fig = plot_superhost_top5(df_rawest, "neighbourhood_cleansed")
                    fig.update_layout(
                        uniformtext_minsize=12,
                        uniformtext_mode='hide',
                        hovermode=False,font=dict(size=18),
                                        legend=dict( font=dict(size=14)),
                                        height=600,margin=dict(t=20, b=20),showlegend=False,yaxis=dict(autorange="reversed")
                    )
                    fig.update_traces(textangle=0,  textposition='outside')

                    fig.update_xaxes(
                    showticklabels=False,  
                    title_text=None,
                    range=[0,120]
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),title_text=None)
                    st.plotly_chart(fig)
            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                At the neighborhood level, the listing distribution is more balanced, with the top five neighborhoods each having around 1,500–2,500 listings. 
                The top two neighborhoods are Bedford-Stuyvesant and Williamsburg, both located in Brooklyn, with superhost rates of 22.3% and 15.1%, 
                respectively. This is notable because although Brooklyn is only the second-largest borough by listing count, its neighborhoods dominate Manhattan’s in the top positions. 
                However, the superhost rates between these two Brooklyn neighborhoods are also quite different.
                </p>
                <p>
                The remaining top neighborhoods are Midtown, Harlem, and Hell’s Kitchen in Manhattan, with superhost rates of 15.1%, 20.9%, and 20.1%, 
                respectively. This suggests that superhost proportions vary across neighborhoods,
                meaning that not all neighborhoods in Manhattan have lower superhost rates, 
                even though the borough-level analysis shows Manhattan with the lowest overall rate.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )
        
    with st.container(border=True):
        st.markdown("#### 🔟 Superhost Distribution For Numerical Features")    
        df_box = df_rawest.copy()
        df_box["amenities_count"] = df_box["amenities"].apply(lambda x: len(x.strip("[]").split(",")) if pd.notna(x) else 0)
        df_box["host_is_superhost"] = df_box["host_is_superhost"].map({True: "Superhost",False: "Non-Superhost"})

        tab1, tab2, tab3, tab4 = st.tabs(["Host Response Rate","Review Scores Rating","Amenities Count","Number of Reviews"])
        
        with tab1:
            col1, col2 = st.columns([1,1])
            with col1:
                with st.container(border=True):    
                    fig = px.box(
                        df_box,
                        x="host_is_superhost",
                        y="host_response_rate",
                        color="host_is_superhost",
                        labels={"host_is_superhost":"Host Type"},
                    )

                    fig.update_layout(
                        height=600,
                        margin=dict(t=20, b=20),
                        showlegend=False,
                        hovermode=False
                    )

                    fig.update_xaxes(title="",
                        tickfont=dict(size=24)
                    )

                    fig.update_yaxes(
                        tickfont=dict(size=18),
                        title_font=dict(size=24)
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### 📝 Descriptive Statistics")

                desc = (
                    df_box
                    .groupby("host_is_superhost")["host_response_rate"]
                    .describe()[["count","mean","std","min","25%","50%","75%","max"]]
                    .round(2)
                    .reset_index()
                )

                st.dataframe(desc, use_container_width=True, hide_index=True)

                st.markdown("#### 🧠 Insight")
                st.markdown("""
                <div style="text-align: justify;">
                <p>
                The distribution of host response rate shows a strong difference between Superhosts and Non-Superhosts. 
                While the median response rate for Non-Superhosts is 0%, the median for Superhosts reaches 100%. 
                This indicates that many regular hosts either rarely respond to inquiries or have missing response activity. 
                Superhosts consistently maintain extremely high response rates, which aligns with Airbnb's 
                expectation that Superhosts provide reliable and timely communication with guests.
                </p>
                </div>
                """, unsafe_allow_html=True)

            with tab2:
                col1, col2 = st.columns([1,1])
                with col1:
                    with st.container(border=True):
                        fig = px.box(
                            df_box,
                            x="host_is_superhost",
                            y="review_scores_rating",
                            color="host_is_superhost",
                            labels={"host_is_superhost":"Host Type"},
                        )

                        fig.update_layout(
                            height=600,
                            margin=dict(t=20, b=20),
                            showlegend=False,
                            hovermode=False
                        )

                        fig.update_xaxes(title="",
                            tickfont=dict(size=24)
                        )

                        fig.update_yaxes(
                            tickfont=dict(size=18),
                            title_font=dict(size=24)
                        )
                        st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.markdown("#### 📝 Descriptive Statistics")

                    desc = (
                        df_box
                        .groupby("host_is_superhost")["review_scores_rating"]
                        .describe()[["count","mean","std","min","25%","50%","75%","max"]]
                        .round(2)
                        .reset_index()
                    )

                    st.dataframe(desc, use_container_width=True, hide_index=True)

                    st.markdown("#### 🧠 Insight")
                    st.markdown("""
                    <div style="text-align: justify;">
                    <p>
                    Review scores rating shows a clear difference between Superhosts and Non-Superhosts.
                    While the median rating for Non-Superhosts is around 4.51, Superhosts have a much higher median (4.89). 
                    This shows that Superhosts consistently maintain higher guest satisfaction levels compared to regular hosts.
                    The distribution also shows that most Superhost listings have ratings very close to the maximum score of 5. In contrast, 
                    Non-Superhosts display a wider spread of ratings.
                    </p>
                    </div>
                    """, unsafe_allow_html=True)

            with tab3:
                col1, col2 = st.columns([1,1])
                with col1:
                    with st.container(border=True):                    
                        fig = px.box(
                            df_box,
                            x="host_is_superhost",
                            y="amenities_count",
                            color="host_is_superhost",
                            labels={"host_is_superhost":"Host Type"},
                        )

                        fig.update_layout(
                            height=600,
                            margin=dict(t=20, b=20),
                            showlegend=False,
                            hovermode=False
                        )

                        fig.update_xaxes(title="",
                            tickfont=dict(size=24)
                        )

                        fig.update_yaxes(
                            tickfont=dict(size=18),
                            title_font=dict(size=24)
                        )
                        st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.markdown("#### 📝 Descriptive Statistics")

                    desc = (
                        df_box
                        .groupby("host_is_superhost")["amenities_count"]
                        .describe()[["count","mean","std","min","25%","50%","75%","max"]]
                        .round(2)
                        .reset_index()
                    )

                    st.dataframe(desc, use_container_width=True, hide_index=True)

                    st.markdown("#### 🧠 Insight")
                    st.markdown("""
                    <div style="text-align: justify;">
                    <p>
                    The amenities coount distribution also shows difference,
                    with Non-Superhosts typically provide around 21 amenities at the median, 
                    Superhosts offer a higher median of approximately 38 amenities. 
                    The upper quartile for Superhosts reaches 48 amenities, 
                    whereas Non-Superhosts reach only about 33 amenities. 
                    This indicates that listings managed by Superhosts generally provide more facilities for more complete guest experience.
                    </p>
                    </div>
                    """, unsafe_allow_html=True)

            with tab4:
                col1, col2 = st.columns([1,1])
                with col1:
                    with st.container(border=True):                    
                        fig = px.box(
                            df_box,
                            x="host_is_superhost",
                            y="number_of_reviews",
                            color="host_is_superhost",
                            labels={"host_is_superhost":"Host Type"},
                        )

                        fig.update_layout(
                            height=600,
                            margin=dict(t=20, b=20),
                            showlegend=False,
                            hovermode=False
                        )

                        fig.update_xaxes(title="",
                            tickfont=dict(size=24)
                        )

                        fig.update_yaxes(
                            tickfont=dict(size=18),
                            title_font=dict(size=24)
                        )
                        st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.markdown("#### 📝 Descriptive Statistics")

                    desc = (
                        df_box
                        .groupby("host_is_superhost")["number_of_reviews"]
                        .describe()[["count","mean","std","min","25%","50%","75%","max"]]
                        .round(2)
                        .reset_index()
                    )

                    st.dataframe(desc, use_container_width=True, hide_index=True)

                    st.markdown("#### 🧠 Insight")
                    st.markdown("""
                    <div style="text-align: justify;">
                    <p>
                    The number of reviews distribution for Superhosts and Non-Superhosts also different. 
                    For Non-Superhosts, the median is only 2 reviews, while Superhosts reach an extremely higher median of 24 reviews. 
                    Similarly, upper quartile for Superhosts reaches around 82 reviews, compared to only 14 for Non-Superhosts. 
                    High-performing hosts tend to accumulate reviews much faster, 
                    reflecting stronger demand and more consistent booking activity.   
                    However, when considering outliers, Non-Superhosts has higher number of reviews, 
                    with a maximum of 3,920 reviews, while the highest for Superhosts is 2,218.   
                    </p>
                    </div>
                    """, unsafe_allow_html=True)


    corr = df.drop(columns="host_is_superhost").corr(numeric_only=True)

    n = len(corr.columns)
    number_labels = list(range(1, n + 1))

    fig = px.imshow(
        corr,
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        labels=dict(color="Correlation"),
        aspect="auto"
    )

    fig.update_layout(width=1000,height=750, coloraxis_showscale=False,margin=dict(l=20, r=20, t=20, b=20))

    fig.update_xaxes(
        tickvals=list(range(n)),
        ticktext=number_labels,
        tickfont=dict(size=14)
    )

    fig.update_yaxes(
        tickvals=list(range(n)),
        ticktext=number_labels,
        tickfont=dict(size=14)
    )

    mask = np.triu(np.ones(corr.shape), k=1).astype(bool)

    corr_pairs = (
        corr.where(mask)
            .stack()
            .reset_index()
    )

    corr_pairs.columns = ['Feature_1', 'Feature_2', 'Correlation']

    corr_pairs = corr_pairs[abs(corr_pairs["Correlation"]) > 0.5]

    corr_pairs = corr_pairs.sort_values(by="Correlation", ascending=False)

    styled = (
        corr_pairs.style
        .background_gradient(subset=["Correlation"], cmap="RdBu_r")
        .format({"Correlation": "{:.2f}"})
    )

    
    with st.container(border=True):
        st.markdown("#### 🔗 Correlation Analysis")
        st.markdown("The dataset used for correlation analysis is the final preprocessed dataset, where only numerical features remain and the data is ready for modeling.")
        tab1, tab2 = st.tabs(["Feature Correlation", "Feature vs Superhost Corellation"])
        with tab1:
            col1, col2 = st.columns([1,1])
            with col1:
                with st.container(border=True):
                    st.markdown("##### ➕ Hover to see x and y variables")
                    st.plotly_chart(fig, use_container_width=False)

            with col2:    
                st.markdown("#### 📌 Pairs of Features with High Correlation Values")
                st.dataframe(corr_pairs, use_container_width=True,hide_index=True)

                
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The feature correlation analysis was conducted using the final preprocessed dataset, 
                which contains only numerical variables prepared for modeling. 
                Prior to this step, several preprocessing procedures were performed, 
                including categorical encoding (using either one-hot encoding or ordinal encoding), 
                missing value handling, and feature scaling for all numerical variables.
                Additionally, a multicollinearity check was carried out, which resulted in the removal of several highly correlated features. 
                Therefore, the heatmap shown above represents the final correlation structure after these preprocessing steps, 
                while the table highlights only the remaining feature pairs with relatively high correlation values.
                </p>
                <p>
                Although a few feature pairs still exhibit correlations above ±0.5, 
                these variables were retained because their relationships are either conceptually meaningful or represent different aspects of the data. 
                For example,
                the correlation between number_of_reviews and review_scores_rating reflects the natural relationship between review activity and rating metrics,
                while the relationship between accommodates and beds represents property capacity characteristics. 
                Similarly, correlations involving geographical variables such as latitude, longitude, and neighbourhood group indicators arise from spatial characteristics of the listings rather than redundant information.
                Since these correlations are still within an acceptable range and each variable provides distinct contextual information relevant to the prediction task, 
                they were retained to preserve potentially useful signals for the modeling stage.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )

            corr = df.corr()

        superhost_corr = corr[["host_is_superhost"]].sort_values(by="host_is_superhost",ascending=False).drop(index="host_is_superhost")

        fig = px.imshow(
            superhost_corr,
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            aspect="auto",
            text_auto=".2f"
        )

        fig.update_layout(
            height=800,
            width=800   ,                
            margin=dict(l=20, r=20, t=20, b=20),
            coloraxis_showscale=False
        )
        
        fig.update_xaxes(title="",tickfont=dict(size=16))
        fig.update_yaxes(title="",tickfont=dict(size=16))
        fig.update_traces(textfont=dict(size=16))

        with tab2:
            col1, col2 = st.columns([1,1])
            with col1:
                with st.container(border=True):
                    st.plotly_chart(fig, use_container_width=False)


            with col2:    
                st.markdown("#### 🧠 Insight")
                st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The correlation with the target variable (host_is_superhost) shows that host_response_rate (0.41), amenities_count (0.34), 
                and number_of_reviews (0.33) have the strongest positive relationships, 
                indicating that active and engaged hosts are more likely to achieve superhost status. 
                Review_scores_rating (0.23) also contributes positively, while variables such as availability_365, beds, 
                and bathrooms show weaker positive correlations. Most geographic indicators, room type variables, 
                and other features have very low correlations, 
                suggesting that location or listing type alone is not a major determinant of superhost status.
                Negative correlations are observed for minimum_nights (-0.24) and maximum_nights (-0.17), 
                implying that listings with longer stay requirements are less likely to be superhosts.
                </p>
                <p>
                Overall, none of the features show a very strong correlation with the target, 
                indicating that superhost status is influenced by a combination of multiple factors rather than a single dominant variable.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )


elif pages == "Superhost Prediction Model & Evaluation":
    st.title("🔮 Superhost Prediction Model & Evaluation")

    st.markdown(
    """
    <div style="text-align: justify;">
        <p>
        Three models were evaluated in this project. A <b>Dummy Classifier</b> was first used as a baseline 
        model to provide a simple benchmark for comparison. Then, two machine learning models were applied: 
        <b>Logistic Regression</b>, which serves as a linear and interpretable classification model, and 
        <b>Random Forest</b>, a tree-based ensemble model capable of capturing more complex relationships 
        within the data. To further improve performance, hyperparameter tuning using 
        <b>GridSearchCV</b> with cross-validation was performed for both models.  
        </p>
    </div>
    """,
    unsafe_allow_html=True
    )
        
    with st.container(border=True):
        st.markdown("### ⚠️ **Note:** Following results use a 4:1 train-test split, with models trained on training data and evaluated on test data.")
    
    with st.container(border=True):
        st.markdown("#### ⚖️ Model Performance Comparison")
        model_results = pd.DataFrame({
        "Model": ["Dummy Baseline","Logistic Regression","Random Forest","Logistic Regression (Tuned)","Random Forest (Tuned)"],
        "Accuracy": [0.82, 0.79, 0.86, 0.79, 0.88],
        "Precision": [0.00, 0.46, 0.57, 0.46, 0.61],
        "Recall": [0.00, 0.87, 0.89, 0.87, 0.86],
        "F1 Score": [0.00, 0.60, 0.70, 0.60, 0.71],
        "ROC-AUC": [0.50, 0.892, 0.942, 0.892, 0.949]
        })

        st.dataframe(model_results.style.format("{:.3f}", subset=["Accuracy","Precision","Recall","F1 Score","ROC-AUC"]).
                     highlight_max(subset=["F1 Score", "ROC-AUC"],color="#c8e6c9"),use_container_width=True,hide_index=True,)
        
        st.markdown("#### 🧠 Insight")
        st.markdown(
            """
            <div style="text-align: justify;">
            <p>
            The baseline model uses a <i>most frequent</i> strategy, meaning it always predicts the majority class (Non-Superhost). 
            Therefore, the accuracy score simply reflects the proportion of Non-Superhost listings in the dataset (0.82). 
            While this produces a relatively high accuracy, the model is unable to detect any Superhosts.
            </p>

            <p>
            Logistic Regression significantly improves the ability to detect Superhosts, achieving a recall of 0.87,
            although the precision remains relatively low. Random Forest provides a better balance between precision and recall, 
            resulting in higher F1-score and overall performance. 
            Hyperparameter tuning does not produce noticeable changes for Logistic Regression,
            but slightly improves the Random Forest model. The best performing model is the tuned Random Forest, 
            achieving the highest F1-score (0.71) and ROC-AUC (0.95), 
            indicating strong capability in distinguishing between Superhost and Non-Superhost listings.
            </p>
            </div>
            """,
            unsafe_allow_html=True
            )
    def plot_confusion_plotly(model, X, y, title):

        cm = confusion_matrix(y, model.predict(X))

        labels = [["TN", "FP"], ["FN", "TP"]]

        text = [
            [f"{labels[i][j]}<br>{cm[i][j]}" for j in range(2)]
            for i in range(2)
        ]

        fig = px.imshow(
            cm,
            color_continuous_scale="RdBu_r",
            text_auto=False
        )

        fig.update_traces(
            text=text,
            texttemplate="%{text}",
            textfont={"size":16}
        )

        fig.update_layout(
            title=dict(
                text=title,x=0.5,
                xanchor="center",
                font=dict(size=20)
            ),
            xaxis_title="Predicted Label",
            yaxis_title="Actual Label",
            coloraxis_showscale=False,
            xaxis=dict(
                tickmode="array",
                tickvals=[0,1],
                ticktext=["Non Superhost","Superhost"]
            ),
            yaxis=dict(
                tickmode="array",
                tickvals=[0,1],
                ticktext=["Non Superhost","Superhost"]
            ),
            yaxis_tickangle=270,
            width=600,
            height=600
        )
        fig.update_xaxes(tickfont=dict(size=20))
        fig.update_yaxes(tickfont=dict(size=20))
        fig.update_traces(textfont=dict(size=28))
        return fig

    baseline = joblib.load("models/dummy_baseline.pkl")
    logreg = joblib.load("models/lr_baseline.pkl")
    rf = joblib.load("models/rf_baseline.pkl")
    best_lr = joblib.load("models/lr_tuned.pkl")
    best_rf = joblib.load("models/rf_tuned.pkl")

    with st.container(border=True):
        st.markdown("#### 💻 Confusion Matrix")
        st.markdown("The confusion matrix was generated using the test dataset obtained from the 4:1 train–test split.")
        tab1, tab2, tab3 = st.tabs(["Baseline", "Logistic Regression (Non-Tuned vs Tuned)", "Random Forest Classifier (Non-Tuned vs Tuned)"])
        with tab1:
            st.plotly_chart(plot_confusion_plotly(baseline, X_test_cleaned, y_test, "Baseline Confusion Matrix"))
           
            st.markdown("#### 🧠 Insight")
            st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The baseline confusion matrix contains only true negatives (TN) and false negatives (FN). 
                This happens because the baseline model uses a most frequent strategy that always predicts the majority class (Non-Superhost). 
                All actual Superhosts are predicted as Non-Superhosts and appear as false negatives.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )
        
        with tab2:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_confusion_plotly(logreg, X_test_cleaned, y_test, "Logistic Regression Confusion Matrix (Non-Tuned)"))
            with col2:
                st.plotly_chart(plot_confusion_plotly(best_lr, X_test_cleaned, y_test, "Logistic Regression Confusion Matrix (Tuned)"))

            st.markdown("#### 🧠 Insight")
            st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The performance of the Logistic Regression model remained almost unchanged after hyperparameter tuning. 
                Both the before-tuning and after-tuning models correctly identified 1,130 true positive cases and 163 false negatives, 
                indicating that the model's ability to detect positive cases did not improve. On the negative class, the differences were minimal, 
                with true negatives decreasing slightly from 4,622 to 4,621 and false positives increasing marginally from 1,138 to 1,139.
                </p>
                <p>
                Overall, the tuning process did not significantly impact the Logistic Regression model's predictive performance. 
                This suggests that the default parameters were already close to optimal for this dataset, and further tuning provided negligible gains.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )
        
        with tab3:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_confusion_plotly(rf, X_test_cleaned, y_test, "Random Forest Confusion Matrix (Non-Tuned)"))
            with col2:
                st.plotly_chart(plot_confusion_plotly(best_rf, X_test_cleaned, y_test, "Random Forest Confusion Matrix (Tuned)"))

            st.markdown("#### 🧠 Insight")
            st.markdown(
                """
                <div style="text-align: justify;">
                <p>
                The Random Forest model showed a noticeable trade-off after hyperparameter tuning. Before tuning, 
                the model achieved 1,151 true positives and 142 false negatives, demonstrating a stronger ability to correctly identify positive cases. 
                However, after tuning, the number of true positives decreased to 1,118, 
                while false negatives increased to 175, indicating a reduced sensitivity toward the positive class.
                </p>

                <p>
                On the other hand, the tuned model improved its performance in identifying negative cases. 
                True negatives increased from 5,109 to 5,240, while false positives decreased from 851 to 720. 
                This means the tuned Random Forest became more conservative in predicting positive cases, 
                reducing false alarms but at the cost of missing more actual positives.
                </p>

                <p>
                Overall, the tuning process shifted the model's behavior toward better precision on the negative class, 
                while slightly sacrificing its ability to detect positive instances.
                </p>
                </div>
                """,
                unsafe_allow_html=True
                )
        

        df_roc = pd.read_csv("data/roc_curve_data.csv")

        fig_roc = px.line(df_roc, x='fpr', y='tpr', color='Model_Label',
                        labels={'fpr':'False Positive Rate', 'tpr':'True Positive Rate', 'Model_Label':'Model'},
                        title='ROC Curve Comparison', width=800, height=600)

        fig_roc.add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1,
            line=dict(dash="dash", color="gray")
        )

        fig_roc.update_layout(
            title=dict(x=0.5, xanchor="center", font=dict(size=20)),
            legend_title_font_size=16,
            legend_font_size=14,
            xaxis_title_font_size=18,
            yaxis_title_font_size=18,
            xaxis_tickfont_size=14,
            yaxis_tickfont_size=14,margin=dict(b=5,t=30)
        )

        

        df_pr = pd.read_csv("data/pr_curve_data.csv")
        
        fig_pr = px.line(df_pr, x='recall', y='precision', color='Model_Label',
                        labels={'recall':'Recall', 'precision':'Precision', 'Model_Label':'Model'},
                        title='Precision-Recall Curve Comparison', width=800, height=600)
        

        fig_pr.update_layout(
            title=dict(x=0.5, xanchor="center", font=dict(size=20)),
            legend_title_font_size=16,
            legend_font_size=14,
            xaxis_title_font_size=18,
            yaxis_title_font_size=18,
            xaxis_tickfont_size=14,
            yaxis_tickfont_size=14,margin=dict(b=5,t=30)
        )


    with st.container(border=True):
        st.markdown("#### 📈 Precision-Recall Curve & ROC-AUC Curve")
        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.plotly_chart(fig_pr, use_container_width=True)
        with col2:
            with st.container(border=True):
                st.plotly_chart(fig_roc, use_container_width=True)

        st.markdown("#### 🧠 Insight")
        st.markdown(
            """
            <div style="text-align: justify;">
            <p>
            The Precision-Recall and ROC curve comparisons across all models show clear performance differences between Logistic Regression and Random Forest. 
            In the Precision-Recall curve, the Random Forest model consistently maintains higher precision across nearly all recall levels compared to Logistic Regression. 
            The tuned Random Forest model also slightly outperforms the untuned version, while the tuned Logistic Regression curve remains identical to the untuned model. 
            This indicates that Random Forest has a stronger capability to maintain precision as recall increases.
            </p>

            <p>
            A similar pattern can be observed in the ROC curve comparison. The Random Forest models achieve higher AUC scores than Logistic Regression, 
            demonstrating better overall classification performance. Additionally, the tuned Random Forest model slightly improves upon the untuned version, 
            while Logistic Regression shows minimal improvement after tuning. These results indicate that Random Forest is more effective in distinguishing 
            between positive and negative classes while maintaining reliable prediction quality.
            </p>

            <p>
            Overall, Random Forest demonstrates superior predictive performance compared to Logistic Regression across both evaluation metrics. 
            Its ability to maintain higher precision across recall levels and achieve stronger class separation makes it a more reliable model 
            for identifying the target class in this problem.
            </p>
            </div>
            """,
            unsafe_allow_html=True
            )
        
    coef_df = pd.read_csv("data/lr_feature_importance.csv")
    coef_df = coef_df.sort_values("Coefficient",key=abs, ascending=True).reset_index(drop=True)

    fig_log = px.bar(
        coef_df,
        x="Coefficient",
        y="Feature",
        category_orders={
        "Feature": coef_df["Feature"].tolist()
          },
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Positive Impact": "green",
            "Negative Impact": "red",
        },
        title= "Logistic Regression Coefficients")

    fig_log.update_layout(yaxis=dict(autorange="reversed"),
            yaxis_title="",
            height=600,margin=dict(t=30, b=0)
        )

    
    perm_df = pd.read_csv("data/rf_permutation_importance.csv")

    perm_df = perm_df.sort_values("Importance_Mean", ascending=False).reset_index(drop=True)

    fig_perm = px.bar(
        perm_df,
        x="Importance_Mean",
        y="Feature",
        orientation="h",
        error_x="Importance_Std",
        title="Random Forest Permutation Importance"
    )

    fig_perm.update_layout(
        yaxis=dict(autorange="reversed"),
        yaxis_title="",
        height=600,
        margin=dict(t=30, b=0)
    )


    shap_values_class1 = joblib.load("models/shap_values_class1.pkl")
        
    shap_importance = pd.DataFrame({
        "Feature": X_test_sample.columns,
        "SHAP Importance": np.abs(shap_values_class1).mean(axis=0)
    })

    shap_importance = shap_importance.sort_values("SHAP Importance",ascending=True).reset_index(drop=True)

    fig_shap = px.bar(
        shap_importance,
        x="SHAP Importance",
        y="Feature",
        orientation="h",
        category_orders={
            "Feature": shap_importance["Feature"].tolist()
        },
        title="Random Forest SHAP Feature Importance"
    )

    fig_shap.update_layout(
        yaxis=dict(autorange="reversed"),
        yaxis_title="",
        height=600,
        margin=dict(t=30, b=0)
    )


    comparison_all = pd.read_csv("data/feature_importance_comparison.csv")

    comparison_long = comparison_all.melt(
    id_vars="Feature",
    value_vars=["Permutation_RF_Norm", "SHAP_RF_Norm", "LogReg_Norm"],
    var_name="Model",
    value_name="Importance")
    
    comparison_long["Model"] = comparison_long["Model"].replace({
        "Permutation_RF_Norm": "Permutation RF",
        "SHAP_RF_Norm": "SHAP RF",
        "LogReg_Norm": "Logistic Regression"
    })

    feature_order = comparison_all.sort_values(
        "SHAP_RF_Norm",
        ascending=True
    )["Feature"].tolist()



    fig_comp = px.bar(
        comparison_long,
        x="Importance",
        y="Feature",
        color="Model",
        orientation="h",
        barmode="group",
        category_orders={"Feature": feature_order},
        title="Feature Importance Comparison (Normalized)"
    )

    fig_comp.update_layout(
        yaxis=dict(autorange="reversed"),
        yaxis_title="",
        height=600,
        margin=dict(t=30, b=0)
    )
    
    with st.container(border=True):
        st.markdown("#### 🎯 Feature Improtance")
        tab1, tab2, tab3, tab4 = st.tabs(["Logistic Regression Coefficients", "Random Forest Permutation Importance", "Random Forest SHAP Feature Importance", "Feature Importance Comparison"])
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                with st.container(border=True):
                    st.plotly_chart(fig_log, use_container_width=True)   

            with col2:
                st.markdown("#### 🧠 Insight")
                st.markdown(
                    """
                    <div style="text-align: justify;">
                    <p>
                    The Logistic Regression feature importance results show that several one-hot encoded (OHE) categorical features, 
                    such as room type and neighbourhood group, have meaningful influence on the model's predictions. 
                    In fact, among the top five most important features, 
                    the first and fourth positions are occupied by the OHE variables representing hotel room and 
                    shared room from the room type category.
                    </p>

                    <p>
                    This occurs because one-hot encoding converts categorical variables into separate binary indicators, 
                    allowing the model to capture how the presence of specific categories influences the probability of the target outcome. 
                    When certain room types appear more frequently in listings associated with the positive class, 
                    the model assigns stronger coefficients to those categories.
                    </p>

                    <p>
                    The other important features include host response rate, host identity verification status, 
                    and the number of amenities provided in the listing. These variables represent characteristics 
                    related to the host's activity and the overall quality of the listing.
                    This indicates that the Logistic Regression model captures both structural factors, 
                    such as accommodation type and neighborhood location, as well as host behavioral factors, 
                    including responsiveness, verification status, and the completeness of amenities. Together, 
                    these features help the model differentiate listings that are more likely to belong to the target class.
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                    )
        
        with tab2:
            col1, col2 = st.columns(2)
            with col1:
                with st.container(border=True):
                    st.plotly_chart(fig_perm, use_container_width=True)   

            with col2:
                st.markdown("#### 🧠 Insight")
                st.markdown(
                    """
                    <div style="text-align: justify;">
                    <p>
                    While Random Forest permutation importance shows similar important features like
                    host response rate as the most important and amenities count also
                    appearing in the top three, the OHE features and host identity
                    verified have much smaller importance compared to Logistic Regression.
                    This occurs because Random Forest distributes importance across correlated
                    features, and binary variables such as OHE categories and verification
                    status usually appear less influential in tree based models.
                    </p>

                    <p>
                    Other important features identified include review scores rating, number
                    of reviews, and availability 365. While the first two still show
                    moderate importance in Logistic Regression, availability 365 appears
                    as the least important feature in the linear model. This suggests
                    that Random Forest captures additional signals related to listing
                    activity and availability patterns that are less emphasized by
                    Logistic Regression.
                    </p>
                    
                    <p>
                    Despite these differences, the permutation importance results still show
                    that host behavioral attributes and listing structural characteristics
                    remain among the most influential factors in the Random Forest
                    model predictions.
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with tab3:
            col1, col2 = st.columns(2)
            with col1:
                with st.container(border=True):
                    st.plotly_chart(fig_shap, use_container_width=True)   

            with col2:
                st.markdown("#### 🧠 Insight")
                st.markdown(
                    """
                    <div style="text-align: justify;">
                    <p>
                    For Random Forest SHAP feature importance, the top five features remain
                    mostly consistent with the permutation importance results. Host response
                    rate, review scores rating, and amenities count still appear among
                    the most influential variables. However, availability 365 becomes more
                    important than number of reviews in the SHAP ranking.
                    </p>

                    <p>
                    Another slight difference in the SHAP results is that minimum nights
                    now appears much more important compared to the permutation importance
                    results. But, binary OHE features and host identity verified remain near the
                    bottom with very small importance values.
                    </p>

                    <p>
                    Overall, this method still highlights that host behavior related features
                    and listing structural characteristics play the most significant role
                    in the Random Forest model predictions
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                    )

        with tab4:
            col1, col2 = st.columns(2)
            with col1:
                with st.container(border=True):
                    st.plotly_chart(fig_comp, use_container_width=True)   

            with col2:
                st.markdown("#### 🧠 Insight")
                st.markdown(
                    """
                    <div style="text-align: justify;">
                    <p>
                    Across all models and feature importance methods, several features consistently
                    appear among the most influential predictors. Host response rate clearly
                    stands out as the strongest feature across Random Forest permutation,
                    Random Forest SHAP, and Logistic Regression results. Other consistently
                    important features include review scores rating, amenities count,
                    number of reviews, and maximum nights, representing key signals
                    related to host responsiveness, listing quality, and listing structure.
                    </p>

                    <p>
                    Despite this overall agreement, there are noticeable differences in how
                    each model emphasizes certain features. Random Forest based methods
                    tend to highlight activity related and operational variables such as
                    maximum nights and number of reviews. In contrast, Logistic Regression
                    assigns stronger importance to several categorical OHE features such
                    as hotel room and shared room, showing the direct influence
                    of room type within the linear model.
                    </p>

                    <p>
                    Overall, considering all models and importance methods together, the
                    five key features that consistently drive the predictions are
                    host response rate, review scores rating, amenities count,
                    number of reviews, and maximum nights. These variables collectively
                    capture host behavior, listing quality, and structural characteristics
                    that play a central role in determining the model predictions.
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                    )

