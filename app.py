import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------
# 1. APP SETTINGS
# ----------------------------
st.set_page_config(
    page_title="MarketWise",
    page_icon="🥬",
    layout="wide"
)

DB_PATH = "marketwise.db"

PRODUCTS = ["Tomato", "Onion", "Potato", "Carrot", "Beans"]
MARKETS = ["Market A", "Market B", "Market C"]

# ----------------------------
# 2. DATABASE
# ----------------------------
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def setup_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS market_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product TEXT NOT NULL,
                market TEXT NOT NULL,
                date TEXT NOT NULL,
                price REAL NOT NULL CHECK(price > 0),
                source TEXT NOT NULL,
                UNIQUE(product, market, date)
            )
        """)
        conn.commit()

def seed_demo_data():
    """Add clearly labelled simulated data only when database is empty."""
    with get_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM market_prices"
        ).fetchone()[0]

        if count > 0:
            return

        base_prices = {
            "Tomato": 30,
            "Onion": 40,
            "Potato": 25,
            "Carrot": 45,
            "Beans": 50
        }

        rng = np.random.default_rng(42)
        today = date.today()
        rows = []

        for product, base_price in base_prices.items():
            for market_index, market in enumerate(MARKETS):
                for day_number in range(120):
                    record_date = today - timedelta(days=119 - day_number)

                    seasonal = (
                        base_price * 0.06 *
                        np.sin(2 * np.pi * day_number / 30)
                    )
                    trend = day_number * 0.015
                    noise = rng.normal(0, 1.5)

                    price = max(
                        1,
                        base_price + market_index * 3 +
                        seasonal + trend + noise
                    )

                    rows.append((
                        product,
                        market,
                        record_date.isoformat(),
                        round(float(price), 2),
                        "SIMULATED DEMO DATA"
                    ))

        conn.executemany("""
            INSERT OR IGNORE INTO market_prices
            (product, market, date, price, source)
            VALUES (?, ?, ?, ?, ?)
        """, rows)
        conn.commit()

def load_data():
    with get_connection() as conn:
        data = pd.read_sql_query(
            """
            SELECT product, market, date, price, source
            FROM market_prices
            ORDER BY date
            """,
            conn
        )
    if not data.empty:
        data["date"] = pd.to_datetime(data["date"])
    return data

def add_price(product, market, record_date, price, source):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO market_prices
            (product, market, date, price, source)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(product, market, date)
            DO UPDATE SET
                price = excluded.price,
                source = excluded.source
        """, (
            product, market, record_date.isoformat(),
            float(price), source
        ))
        conn.commit()

# ----------------------------
# 3. MACHINE LEARNING FEATURES
# ----------------------------
FEATURE_COLUMNS = [
    "product", "market",
    "lag_1", "lag_2", "lag_3", "lag_7",
    "rolling_mean_3", "rolling_mean_7",
    "rolling_std_7", "day_of_week", "month"
]

def build_features(data):
    if data.empty:
        return pd.DataFrame()

    work = data.copy()

    # Ensure required source columns exist
    required = ["product", "market", "date", "price"]
    missing = [col for col in required if col not in work.columns]

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    work["date"] = pd.to_datetime(work["date"])
    work["price"] = pd.to_numeric(work["price"], errors="coerce")

    work = work.dropna(subset=required)
    work = work.sort_values(
        ["product", "market", "date"]
    ).reset_index(drop=True)

    grouped = work.groupby(
        ["product", "market"],
        sort=False
    )

    work["lag_1"] = grouped["price"].shift(1)
    work["lag_2"] = grouped["price"].shift(2)
    work["lag_3"] = grouped["price"].shift(3)
    work["lag_7"] = grouped["price"].shift(7)

    work["rolling_mean_3"] = grouped["price"].transform(
        lambda s: s.shift(1).rolling(3).mean()
    )

    work["rolling_mean_7"] = grouped["price"].transform(
        lambda s: s.shift(1).rolling(7).mean()
    )

    work["rolling_std_7"] = grouped["price"].transform(
        lambda s: s.shift(1).rolling(7).std()
    )

    work["day_of_week"] = work["date"].dt.dayofweek
    work["month"] = work["date"].dt.month

    featured = work.dropna().reset_index(drop=True)

    return featured

def train_and_evaluate(data):
    featured = build_features(data)

    # Check whether enough data is available
    if featured.empty or len(featured) < 30:
        return None, None, "Not enough historical records."

    # Check required feature columns
    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in featured.columns
    ]

    if missing_columns:
        return None, None, f"Missing columns: {missing_columns}"

    if "price" not in featured.columns:
        return None, None, "Target price column is missing."

    # Sort dates for chronological splitting
    unique_dates = np.array(
        sorted(featured["date"].unique())
    )

    split_at = int(len(unique_dates) * 0.8)

    if split_at <= 0 or split_at >= len(unique_dates):
        return None, None, "Not enough dates for testing."

    cutoff = unique_dates[split_at]

    train = featured[featured["date"] < cutoff]
    test = featured[featured["date"] >= cutoff]

    if train.empty or test.empty:
        return None, None, "Training or testing data is empty."

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                ["product", "market"]
            )
        ],
        remainder="passthrough"
    )

    # Create model
    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42
            )
        )
    ])

   # DEBUGGING CODE - ADD HERE
    st.write("Available columns:", list(train.columns))
    st.write("Required columns:", FEATURE_COLUMNS)

    missing = [
        col for col in FEATURE_COLUMNS
        if col not in train.columns
    ]

    st.write("Missing columns:", missing)

    # Train model once
    model.fit(
        train[FEATURE_COLUMNS],
        train["price"]
    )

    # Predict test data
    predictions = model.predict(
        test[FEATURE_COLUMNS]
    )

    # Calculate evaluation metrics
    metrics = {
        "MAE": mean_absolute_error(
            test["price"], predictions
        ),
        "RMSE": np.sqrt(
            mean_squared_error(test["price"], predictions)
        ),
        "R2": r2_score(
            test["price"], predictions
        ),
        "baseline_MAE": mean_absolute_error(
            test["price"], test["lag_1"]
        )
    }

    # Train final model using all available data
    final_model = Pipeline([
        (
            "preprocessor",
            ColumnTransformer(
                transformers=[
                    (
                        "categories",
                        OneHotEncoder(handle_unknown="ignore"),
                        ["product", "market"]
                    )
                ],
                remainder="passthrough"
            )
        ),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42
            )
        )
    ])

    final_model.fit(
        featured[FEATURE_COLUMNS],
        featured["price"]
    )

    # Store actual and predicted values
    evaluation_rows = test[
        ["date", "product", "market", "price", "lag_1"]
    ].copy()

    evaluation_rows["predicted_price"] = predictions

    return final_model, (metrics, evaluation_rows), None

def predict_next_day(model, data, product, market):
    history = data[
        (data["product"] == product) &
        (data["market"] == market)
    ].sort_values("date")

    if len(history) < 8:
        return None, "At least 8 dated price records are needed."

    prices = history["price"].astype(float).to_numpy()
    last_date = pd.to_datetime(history["date"]).max()
    next_date = last_date + pd.Timedelta(days=1)

    input_row = pd.DataFrame([{
        "product": product,
        "market": market,
        "lag_1": prices[-1],
        "lag_2": prices[-2],
        "lag_3": prices[-3],
        "lag_7": prices[-7],
        "rolling_mean_3": np.mean(prices[-3:]),
        "rolling_mean_7": np.mean(prices[-7:]),
        "rolling_std_7": np.std(prices[-7:], ddof=1),
        "day_of_week": next_date.dayofweek,
        "month": next_date.month
    }])

    prediction = float(model.predict(input_row[FEATURE_COLUMNS])[0])
    return max(0.01, prediction), next_date.date().isoformat()

# ----------------------------
# 4. START APPLICATION
# ----------------------------
setup_database()
seed_demo_data()
data = load_data()

st.title("🥬 MarketWise")
st.subheader("AI-powered local market price comparison and prediction")
st.caption(
    "Hackathon prototype. Demo records are simulated until you replace "
    "them with verified local prices."
)

if data.empty:
    st.error("No price records found. Please add market prices.")
    st.stop()

# Sidebar
st.sidebar.header("MarketWise Menu")
page = st.sidebar.radio(
    "Choose a page",
    ["Overview", "Compare Markets", "AI Price Prediction",
     "Add Market Price", "Price History"]
)

# Common summary metrics
latest_date = data["date"].max()
latest_data = data[data["date"] == latest_date]

if page == "Overview":
    st.header("Market Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Price records", f"{len(data):,}")
    c2.metric("Products", data["product"].nunique())
    c3.metric("Markets", data["market"].nunique())

    st.info(
        f"Latest date in the database: {latest_date.date()}. "
        "A latest date is not necessarily today's live market price."
    )

    product = st.selectbox("Choose a product", PRODUCTS)
    product_data = data[data["product"] == product]

    latest_by_market = (
        product_data.sort_values("date")
        .groupby("market")
        .tail(1)
        .sort_values("price")
    )

    st.subheader(f"Latest recorded {product} prices")
    st.dataframe(
        latest_by_market[["market", "date", "price", "source"]],
        use_container_width=True,
        hide_index=True
    )

    if not latest_by_market.empty:
        cheapest = latest_by_market.iloc[0]
        st.success(
            f"Lowest latest recorded price: {cheapest['market']} "
            f"at ₹{cheapest['price']:.2f} per kg."
        )

    chart = px.line(
        product_data,
        x="date",
        y="price",
        color="market",
        markers=True,
        title=f"{product} price history"
    )
    chart.update_layout(yaxis_title="Price (₹ per kg)")
    st.plotly_chart(chart, use_container_width=True)

elif page == "Compare Markets":
    st.header("Compare Local Markets")
    product = st.selectbox("Select vegetable", PRODUCTS)

    product_data = data[data["product"] == product]
    latest_by_market = (
        product_data.sort_values("date")
        .groupby("market")
        .tail(1)
        .sort_values("price")
    )

    st.dataframe(
        latest_by_market[["market", "date", "price", "source"]],
        use_container_width=True,
        hide_index=True
    )

    if len(latest_by_market) >= 2:
        cheapest = latest_by_market.iloc[0]["price"]
        highest = latest_by_market.iloc[-1]["price"]
        quantity = st.number_input(
            "How many kilograms do you plan to buy?",
            min_value=1.0, value=5.0, step=1.0
        )
        st.metric(
            "Potential savings versus most expensive market",
            f"₹{(highest - cheapest) * quantity:.2f}"
        )
        st.caption(
            "This is a comparison of the latest recorded prices, "
            "not a guarantee of current shop prices."
        )

    fig = px.bar(
        latest_by_market,
        x="market",
        y="price",
        color="market",
        title=f"Latest recorded {product} price by market"
    )
    fig.update_layout(yaxis_title="Price (₹ per kg)")
    st.plotly_chart(fig, use_container_width=True)

elif page == "AI Price Prediction":
    st.header("AI Next-day Price Prediction")
    st.warning(
        "Forecasts are estimates based on the records in this prototype. "
        "They are not guaranteed prices or live market quotations."
    )

    product = st.selectbox("Choose vegetable", PRODUCTS)
    market = st.selectbox("Choose market", MARKETS)

    with st.spinner("Training and evaluating the model..."):
        model, evaluation, error = train_and_evaluate(data)

    if error:
        st.error(error)
    else:
        metrics, evaluation_rows = evaluation

        prediction, prediction_date = predict_next_day(
            model, data, product, market
        )

        if prediction is not None:
            history = data[
                (data["product"] == product) &
                (data["market"] == market)
            ].sort_values("date")

            last_price = float(history.iloc[-1]["price"])

            col1, col2 = st.columns(2)
            col1.metric(
                "Last recorded price",
                f"₹{last_price:.2f}/kg"
            )
            col2.metric(
                f"Estimated price for {prediction_date}",
                f"₹{prediction:.2f}/kg",
                delta=f"₹{prediction-last_price:.2f} vs last record"
            )

        st.subheader("Model evaluation on held-out historical dates")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"₹{metrics['MAE']:.2f}")
        m2.metric("RMSE", f"₹{metrics['RMSE']:.2f}")
        m3.metric("R²", f"{metrics['R2']:.3f}")

        st.write(
            f"Previous-day baseline MAE: ₹{metrics['baseline_MAE']:.2f}"
        )

        st.caption(
            "Evaluation uses a chronological holdout. Simulated demo data "
            "cannot establish real-world forecasting performance."
        )

        chosen_eval = evaluation_rows[
            (evaluation_rows["product"] == product) &
            (evaluation_rows["market"] == market)
        ]

        if not chosen_eval.empty:
            chart_data = chosen_eval.melt(
                id_vars=["date"],
                value_vars=["price", "predicted_price"],
                var_name="series",
                value_name="price_value"
            )
            fig = px.line(
                chart_data,
                x="date",
                y="price_value",
                color="series",
                markers=True,
                title="Actual vs model prediction on test dates"
            )
            fig.update_layout(yaxis_title="Price (₹ per kg)")
            st.plotly_chart(fig, use_container_width=True)

elif page == "Add Market Price":
    st.header("Submit a Market Price")
    st.write(
        "Enter a price you personally checked. Use the source field "
        "to explain where it came from."
    )

    with st.form("price_form"):
        product = st.selectbox("Vegetable", PRODUCTS)
        market = st.selectbox("Market", MARKETS)
        record_date = st.date_input("Date observed", value=date.today())
        price = st.number_input(
            "Price per kg (₹)",
            min_value=0.01,
            value=30.0,
            step=0.5
        )
        source = st.text_input(
            "Source / notes",
            value="Manually checked by team"
        )
        submitted = st.form_submit_button("Save market price")

    if submitted:
        add_price(product, market, record_date, price, source.strip() or "User entry")
        st.success(
            "Price saved. The dashboard and prediction will use the updated database."
        )
        st.rerun()

elif page == "Price History":
    st.header("Historical Price Records")
    product = st.selectbox("Filter by vegetable", ["All"] + PRODUCTS)

    filtered = data if product == "All" else data[data["product"] == product]

    st.dataframe(
        filtered.sort_values("date", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download displayed records as CSV",
        data=csv,
        file_name="marketwise_price_history.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "MarketWise Hackathon Prototype | Verify prices before making "
    "purchasing decisions."
)
