import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
MODEL_DIR = "models"
@st.cache_resource
def load_models():

    lr = joblib.load(
        os.path.join(MODEL_DIR, "logistic_regression.pkl")
    )

    home_poisson = joblib.load(
        os.path.join(MODEL_DIR, "home_poisson.pkl")
    )

    away_poisson = joblib.load(
        os.path.join(MODEL_DIR, "away_poisson.pkl")
    )

    config = joblib.load(
        os.path.join(MODEL_DIR, "ensemble_config.pkl")
    )

    return lr, home_poisson, away_poisson, config


lr_model, home_model, away_model, ensemble_config = load_models()

st.success("MatchMind AI models loaded successfully.")
# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(
    page_title="MatchMind AI",
    page_icon="⚽",
    layout="wide"
)

# -----------------------------
# COLOURS AND DESIGN
# -----------------------------
st.markdown("""
<style>
.stApp {
    background-color: #081321;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background-color: #101F30;
}
h1, h2, h3 {
    color: #F1F5F9;
}
p, label {
    color: #B8C5D6;
}
[data-testid="stMetric"] {
    background-color: #12263A;
    border: 1px solid #1F3B50;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #20D99A;
}
div.stButton > button {
    background-color: #10B981;
    color: #061521;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("⚽ MatchMind AI")
st.sidebar.caption("Premier League prediction platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Match Predictor",
        "Team Analysis",
        "League Insights",
        "Model Centre"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI-powered football analytics")
st.sidebar.caption("Project version 0.1")

# -----------------------------
# DASHBOARD
# -----------------------------
if page == "Dashboard":

    st.title("MatchMind AI")
    st.subheader("Premier League Analytics Dashboard")
    st.write(
        "Explore team performance, match predictions "
        "and statistical insights."
    )

    st.divider()

    # TOP METRICS — DEMO VALUES
    st.caption("PLATFORM OVERVIEW — DEMONSTRATION VALUES")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Matches analysed", "380")
    col2.metric("Teams tracked", "20")
    col3.metric("Model accuracy", "—")
    col4.metric("Predictions made", "0")

    st.write("")

    # CHART DATA — DEMONSTRATION ONLY
    left, right = st.columns(2)

    with left:
        st.subheader("Team performance")

        team_data = pd.DataFrame({
            "Team": ["Arsenal", "Liverpool", "Man City",
                     "Chelsea", "Newcastle"],
            "Points": [78, 75, 72, 64, 59]
        })

        fig = px.bar(
            team_data,
            x="Team",
            y="Points",
            color="Points",
            color_continuous_scale=["#126B54", "#20D99A"],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#081321",
            plot_bgcolor="#081321",
            showlegend=False,
            coloraxis_showscale=False
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Goals scored")

        goals_data = pd.DataFrame({
            "Month": ["Aug", "Sep", "Oct", "Nov",
                      "Dec", "Jan"],
            "Goals": [82, 95, 88, 101, 110, 97]
        })

        fig2 = px.line(
            goals_data,
            x="Month",
            y="Goals",
            markers=True,
            template="plotly_dark"
        )

        fig2.update_traces(
            line=dict(color="#20D99A", width=3),
            marker=dict(size=8)
        )

        fig2.update_layout(
            paper_bgcolor="#081321",
            plot_bgcolor="#081321"
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # UPCOMING FIXTURES — PLACEHOLDERS
    st.subheader("Featured fixtures")
    st.caption("Example fixtures — not live match information")

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("**Arsenal**")
        st.markdown("### vs")
        st.markdown("**Liverpool**")
        st.caption("Prediction: coming soon")

    with f2:
        st.markdown("**Chelsea**")
        st.markdown("### vs")
        st.markdown("**Newcastle**")
        st.caption("Prediction: coming soon")

    with f3:
        st.markdown("**Man City**")
        st.markdown("### vs")
        st.markdown("**Tottenham**")
        st.caption("Prediction: coming soon")

    st.divider()

    st.caption(
        "MatchMind AI is an educational football analytics project. "
        "Predictions will be probabilities, not guaranteed outcomes."
    )

# -----------------------------
# OTHER PAGES — TO BUILD LATER
# -----------------------------
else:
    st.title(page)
    st.write("This section is under development.")
    st.info("We'll build this feature in a later stage.")
