
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
import numpy as np

from collections import defaultdict, deque
from scipy.stats import poisson

# =====================================================
# PAGE SETTINGS
# =====================================================

st.set_page_config(
    page_title="MatchMind AI",
    page_icon="⚽",
    layout="wide"
)

# =====================================================
# MODEL LOADING
# =====================================================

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


try:
    lr_model, home_model, away_model, ensemble_config = load_models()
    models_loaded = True

except Exception as e:
    models_loaded = False
    st.error(f"Could not load AI models: {e}")


# =====================================================
# DESIGN AND COLOURS
# =====================================================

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
    padding: 10px 20px;
}

div.stButton > button:hover {
    background-color: #20D99A;
    color: #061521;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("⚽ MatchMind AI")

st.sidebar.caption(
    "Premier League prediction platform"
)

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
st.sidebar.caption("Project version 0.2")

if models_loaded:
    st.sidebar.success("AI models online")
else:
    st.sidebar.error("AI models unavailable")


# =====================================================
# TEAM LIST
# =====================================================

teams = [
    "Arsenal",
    "Aston Villa",
    "Bournemouth",
    "Brentford",
    "Brighton",
    "Burnley",
    "Cardiff",
    "Chelsea",
    "Crystal Palace",
    "Everton",
    "Fulham",
    "Huddersfield",
    "Hull",
    "Ipswich",
    "Leeds",
    "Leicester",
    "Liverpool",
    "Luton",
    "Manchester City",
    "Manchester United",
    "Newcastle",
    "Norwich",
    "Nottingham Forest",
    "Sheffield United",
    "Southampton",
    "Sunderland",
    "Swansea",
    "Tottenham",
    "Watford",
    "West Brom",
    "West Ham",
    "Wolves"
]


# =====================================================
# FEATURE DATA
# =====================================================

# IMPORTANT:
# This file must contain the latest historical match data.
# We will build and connect this file in the next stage.

DATA_FILE = "data/matches.csv"


@st.cache_data
def load_historical_data():

    if not os.path.exists(DATA_FILE):
        return None

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG"
    ]

    if not all(col in df.columns for col in required_columns):
        return None

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["FTHG"] = pd.to_numeric(
        df["FTHG"],
        errors="coerce"
    )

    df["FTAG"] = pd.to_numeric(
        df["FTAG"],
        errors="coerce"
    )

    df = df.dropna(
        subset=required_columns
    )

    return df.sort_values("Date").reset_index(drop=True)


matches = load_historical_data()


# =====================================================
# HISTORICAL FORM ENGINE
# =====================================================

def build_live_histories(matches):

    team_history = defaultdict(
        lambda: deque(maxlen=10)
    )

    home_history = defaultdict(
        lambda: deque(maxlen=10)
    )

    away_history = defaultdict(
        lambda: deque(maxlen=10)
    )

    for _, match in matches.iterrows():

        home = match["HomeTeam"]
        away = match["AwayTeam"]

        hg = int(match["FTHG"])
        ag = int(match["FTAG"])

        hp = 3 if hg > ag else (1 if hg == ag else 0)
        ap = 3 if ag > hg else (1 if ag == hg else 0)

        team_history[home].append(
            (hg, ag, hp)
        )

        team_history[away].append(
            (ag, hg, ap)
        )

        home_history[home].append(
            (hg, ag, hp)
        )

        away_history[away].append(
            (ag, hg, ap)
        )

    return team_history, home_history, away_history


def get_stats(history, n=10):

    recent = list(history)[-n:]

    if not recent:
        return 1.3, 1.3, 1.0

    gf = np.mean([x[0] for x in recent])
    ga = np.mean([x[1] for x in recent])
    points = np.mean([x[2] for x in recent])

    return gf, ga, points


def build_match_features(home, away):

    h5 = get_stats(team_history[home], 5)
    h10 = get_stats(team_history[home], 10)

    a5 = get_stats(team_history[away], 5)
    a10 = get_stats(team_history[away], 10)

    hv = get_stats(home_history[home], 10)
    av = get_stats(away_history[away], 10)

    features = {

        "Home_GF_5": h5[0],
        "Home_GA_5": h5[1],
        "Home_Points_5": h5[2],

        "Home_GF_10": h10[0],
        "Home_GA_10": h10[1],
        "Home_Points_10": h10[2],

        "Away_GF_5": a5[0],
        "Away_GA_5": a5[1],
        "Away_Points_5": a5[2],

        "Away_GF_10": a10[0],
        "Away_GA_10": a10[1],
        "Away_Points_10": a10[2],

        "Home_AtHome_GF_10": hv[0],
        "Home_AtHome_GA_10": hv[1],
        "Home_AtHome_Points_10": hv[2],

        "Away_Away_GF_10": av[0],
        "Away_Away_GA_10": av[1],
        "Away_Away_Points_10": av[2]
    }

    return pd.DataFrame([features])


# =====================================================
# PREDICTION ENGINE
# =====================================================

def predict_match(home, away):

    if not models_loaded:
        raise RuntimeError("AI models are not loaded.")

    if matches is None or len(matches) == 0:
        raise RuntimeError(
            "Historical match data is missing."
        )

    if home not in team_history or away not in team_history:
        raise ValueError(
            "One or both teams are missing from historical data."
        )

    features = build_match_features(home, away)

    features = features[
        ensemble_config["feature_columns"]
    ]

    # Logistic Regression probabilities

    lr_raw = lr_model.predict_proba(features)[0]

    lr_probs = np.array([
        lr_raw[list(lr_model.classes_).index("H")],
        lr_raw[list(lr_model.classes_).index("D")],
        lr_raw[list(lr_model.classes_).index("A")]
    ])

    # Expected goals

    home_xg = float(
        home_model.predict(features)[0]
    )

    away_xg = float(
        away_model.predict(features)[0]
    )

    # Independent Poisson score probabilities

    goals = np.arange(9)

    home_goal_probs = poisson.pmf(
        goals,
        home_xg
    )

    away_goal_probs = poisson.pmf(
        goals,
        away_xg
    )

    score_matrix = np.outer(
        home_goal_probs,
        away_goal_probs
    )

    poisson_probs = np.array([

        np.tril(score_matrix, -1).sum(),

        np.trace(score_matrix),

        np.triu(score_matrix, 1).sum()

    ])

    poisson_probs = (
        poisson_probs / poisson_probs.sum()
    )

    # Ensemble prediction

    final_probs = (

        ensemble_config["lr_weight"] * lr_probs

        +

        ensemble_config["poisson_weight"] * poisson_probs

    )

    # Most likely score

    best_score = np.unravel_index(
        np.argmax(score_matrix),
        score_matrix.shape
    )

    return {

        "Home": home,
        "Away": away,

        "Home Win": final_probs[0],
        "Draw": final_probs[1],
        "Away Win": final_probs[2],

        "Home xG": home_xg,
        "Away xG": away_xg,

        "Predicted Score": (
            f"{best_score[0]}-{best_score[1]}"
        )
    }


# =====================================================
# INITIALISE HISTORIES
# =====================================================

if matches is not None:

    team_history, home_history, away_history = (
        build_live_histories(matches)
    )

else:

    team_history = defaultdict(
        lambda: deque(maxlen=10)
    )

    home_history = defaultdict(
        lambda: deque(maxlen=10)
    )

    away_history = defaultdict(
        lambda: deque(maxlen=10)
    )


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.title("MatchMind AI")

    st.subheader(
        "Premier League Analytics Dashboard"
    )

    st.write(
        "Explore team performance, match predictions "
        "and statistical insights."
    )

    st.divider()

    st.caption(
        "PLATFORM OVERVIEW"
    )

    col1, col2, col3, col4 = st.columns(4)

    if matches is not None:

        col1.metric(
            "Matches analysed",
            f"{len(matches):,}"
        )

        col2.metric(
            "Teams tracked",
            matches["HomeTeam"].nunique()
        )

    else:

        col1.metric(
            "Matches analysed",
            "Unavailable"
        )

        col2.metric(
            "Teams tracked",
            "Unavailable"
        )

    col3.metric(
        "Model accuracy",
        "54.15%*"
    )

    col4.metric(
        "Predictions made",
        "0"
    )

    st.caption(
        "*Historical validation benchmark, not a live performance guarantee."
    )

    st.write("")

    if matches is not None:

        left, right = st.columns(2)

        with left:

            st.subheader("Team performance")

            team_points = {}

            for team in matches["HomeTeam"].unique():

                home_games = matches[
                    matches["HomeTeam"] == team
                ]

                away_games = matches[
                    matches["AwayTeam"] == team
                ]

                home_points = sum(
                    3 if h > a else 1 if h == a else 0
                    for h, a in zip(
                        home_games["FTHG"],
                        home_games["FTAG"]
                    )
                )

                away_points = sum(
                    3 if a > h else 1 if h == a else 0
                    for h, a in zip(
                        away_games["FTHG"],
                        away_games["FTAG"]
                    )
                )

                team_points[team] = (
                    home_points + away_points
                )

            team_data = pd.DataFrame({
                "Team": list(team_points.keys()),
                "Points": list(team_points.values())
            }).sort_values(
                "Points",
                ascending=False
            ).head(10)

            fig = px.bar(
                team_data,
                x="Team",
                y="Points",
                color="Points",
                color_continuous_scale=[
                    "#126B54",
                    "#20D99A"
                ],
                template="plotly_dark"
            )

            fig.update_layout(
                paper_bgcolor="#081321",
                plot_bgcolor="#081321",
                showlegend=False,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader("Goals scored")

            goals_data = matches.copy()

            goals_data["Month"] = (
                goals_data["Date"].dt.strftime("%b")
            )

            monthly = goals_data.groupby(
                "Month"
            ).agg(
                Goals=("FTHG", "sum")
            )

            fig2 = px.bar(
                monthly.reset_index(),
                x="Month",
                y="Goals",
                template="plotly_dark"
            )

            fig2.update_traces(
                marker_color="#20D99A"
            )

            fig2.update_layout(
                paper_bgcolor="#081321",
                plot_bgcolor="#081321"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

    else:

        st.warning(
            "Historical data has not been connected yet."
        )

    st.divider()

    st.subheader("Featured fixtures")

    st.info(
        "Live fixtures will be connected in a future update."
    )

    st.caption(
        "MatchMind AI is an educational football analytics project. "
        "Predictions are probabilities, not guaranteed outcomes."
    )


# =====================================================
# MATCH PREDICTOR
# =====================================================

elif page == "Match Predictor":

    st.title("Match Predictor")

    st.write(
        "Generate AI-powered Premier League match predictions."
    )

    st.divider()

    if matches is None:

        st.error(
            "Historical match data is missing. "
            "The predictor cannot run until data/matches.csv "
            "has been added to the GitHub repository."
        )

    elif not models_loaded:

        st.error(
            "The prediction models could not be loaded."
        )

    else:

        st.caption("SELECT YOUR FIXTURE")

        col1, col2 = st.columns(2)

        with col1:

            home_team = st.selectbox(
                "HOME TEAM",
                sorted(team_history.keys()),
                key="home_team"
            )

        with col2:

            away_options = sorted(
                team for team in team_history.keys()
                if team != home_team
            )

            away_team = st.selectbox(
                "AWAY TEAM",
                away_options,
                key="away_team"
            )

        st.write("")

        if st.button(
            "⚽ GENERATE PREDICTION",
            use_container_width=True
        ):

            try:

                result = predict_match(
                    home_team,
                    away_team
                )

                st.session_state["last_prediction"] = result

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )

        if "last_prediction" in st.session_state:

            result = st.session_state[
                "last_prediction"
            ]

            st.divider()

            st.subheader(
                f"{result['Home']} vs {result['Away']}"
            )

            st.caption(
                "AI MATCH PREDICTION"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Home Win",
                f"{result['Home Win']:.1%}"
            )

            c2.metric(
                "Draw",
                f"{result['Draw']:.1%}"
            )

            c3.metric(
                "Away Win",
                f"{result['Away Win']:.1%}"
            )

            st.write("")

            st.subheader("Outcome probabilities")

            probability_data = pd.DataFrame({

                "Outcome": [
                    result["Home"],
                    "Draw",
                    result["Away"]
                ],

                "Probability": [

                    result["Home Win"],
                    result["Draw"],
                    result["Away Win"]

                ]

            })

            fig = px.bar(
                probability_data,
                x="Outcome",
                y="Probability",
                color="Outcome",
                color_discrete_sequence=[
                    "#10B981",
                    "#94A3B8",
                    "#DC7777"
                ],
                template="plotly_dark"
            )

            fig.update_layout(
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1],
                paper_bgcolor="#081321",
                plot_bgcolor="#081321",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.divider()

            st.subheader("Expected goals")

            x1, x2 = st.columns(2)

            x1.metric(
                f"{result['Home']} xG",
                f"{result['Home xG']:.2f}"
            )

            x2.metric(
                f"{result['Away']} xG",
                f"{result['Away xG']:.2f}"
            )

            st.divider()

            st.subheader("Most likely scoreline")

            st.markdown(
                f"""
                <div style="
                    background-color:#12263A;
                    border:1px solid #1F3B50;
                    border-radius:15px;
                    padding:30px;
                    text-align:center;
                ">
                    <h1 style="
                        color:#20D99A;
                        font-size:55px;
                    ">
                        {result['Predicted Score']}
                    </h1>
                    <p>Predicted scoreline</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Predictions are model estimates, not guaranteed results. "
                "The underlying historical data must be kept up to date."
            )


# =====================================================
# TEAM ANALYSIS
# =====================================================

elif page == "Team Analysis":

    st.title("Team Analysis")

    st.write(
        "Explore historical Premier League team performance."
    )

    if matches is None:

        st.warning(
            "Connect historical match data to use this section."
        )

    else:

        selected_team = st.selectbox(
            "Select a team",
            sorted(
                set(matches["HomeTeam"]).union(
                    set(matches["AwayTeam"])
                )
            )
        )

        home_games = matches[
            matches["HomeTeam"] == selected_team
        ]

        away_games = matches[
            matches["AwayTeam"] == selected_team
        ]

        wins = (
            (home_games["FTHG"] > home_games["FTAG"]).sum()
            +
            (away_games["FTAG"] > away_games["FTHG"]).sum()
        )

        draws = (
            (home_games["FTHG"] == home_games["FTAG"]).sum()
            +
            (away_games["FTHG"] == away_games["FTAG"]).sum()
        )

        losses = (
            (home_games["FTHG"] < home_games["FTAG"]).sum()
            +
            (away_games["FTAG"] < away_games["FTHG"]).sum()
        )

        a, b, c = st.columns(3)

        a.metric("Wins", wins)
        b.metric("Draws", draws)
        c.metric("Losses", losses)

        st.subheader("Results breakdown")

        result_data = pd.DataFrame({

            "Result": [
                "Wins",
                "Draws",
                "Losses"
            ],

            "Matches": [
                wins,
                draws,
                losses
            ]

        })

        fig = px.pie(
            result_data,
            names="Result",
            values="Matches",
            template="plotly_dark",
            color_discrete_sequence=[
                "#10B981",
                "#94A3B8",
                "#DC7777"
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =====================================================
# LEAGUE INSIGHTS
# =====================================================

elif page == "League Insights":

    st.title("League Insights")

    st.write(
        "Explore league-wide historical statistics."
    )

    if matches is None:

        st.warning(
            "Historical match data is not available."
        )

    else:

        total_matches = len(matches)

        total_goals = (
            matches["FTHG"].sum()
            +
            matches["FTAG"].sum()
        )

        average_goals = (
            total_goals / total_matches
        )

        home_wins = (
            matches["FTHG"] > matches["FTAG"]
        ).sum()

        draws = (
            matches["FTHG"] == matches["FTAG"]
        ).sum()

        away_wins = (
            matches["FTHG"] < matches["FTAG"]
        ).sum()

        a, b, c = st.columns(3)

        a.metric(
            "Matches",
            f"{total_matches:,}"
        )

        b.metric(
            "Total goals",
            f"{total_goals:,}"
        )

        c.metric(
            "Average goals",
            f"{average_goals:.2f}"
        )

        st.divider()

        st.subheader("Match outcomes")

        outcomes = pd.DataFrame({

            "Outcome": [
                "Home wins",
                "Draws",
                "Away wins"
            ],

            "Matches": [
                home_wins,
                draws,
                away_wins
            ]

        })

        fig = px.bar(
            outcomes,
            x="Outcome",
            y="Matches",
            color="Outcome",
            template="plotly_dark",
            color_discrete_sequence=[
                "#10B981",
                "#94A3B8",
                "#DC7777"
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =====================================================
# MODEL CENTRE
# =====================================================

elif page == "Model Centre":

    st.title("Model Centre")

    st.write(
        "Explore the machine learning systems powering MatchMind AI."
    )

    st.divider()

    st.subheader("Active models")

    st.markdown(
        """
        **1. Logistic Regression**

        Predicts home win, draw and away win probabilities.

        **2. Home Poisson Regression**

        Estimates expected home goals.

        **3. Away Poisson Regression**

        Estimates expected away goals.

        **4. Ensemble System**

        Combines the classification and goal models.
        """
    )

    st.divider()

    st.subheader("Historical validation benchmark")

    metrics = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Poisson",
            "Ensemble"
        ],

        "Accuracy": [
            0.5415,
            0.5310,
            0.5354
        ],

        "Log Loss": [
            0.9869,
            0.9841,
            0.9840
        ]

    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are historical validation results, not "
        "guaranteed future performance."
    )

    st.divider()

    st.subheader("Model status")

    if models_loaded:

        st.success(
            "All four model files loaded successfully."
        )

    else:

        st.error(
            "One or more model files could not be loaded."
        )

    if matches is not None:

        st.success(
            f"Historical data connected: {len(matches):,} matches."
        )

    else:

        st.warning(
            "Historical data has not yet been connected."
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "MatchMind AI | Premier League Football Analytics | "
    "Educational prediction project"
)
