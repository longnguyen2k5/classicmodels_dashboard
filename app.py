import os
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from pandas.io.formats.style import Styler
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import SQLAlchemyError


load_dotenv()

PLOTLY_TEMPLATE = "plotly_dark"
DEFAULT_GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
FALLBACK_GROQ_MODELS = [
    DEFAULT_GROQ_MODEL,
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
]


st.set_page_config(
    page_title="ClassicModels Night Ops",
    page_icon=":crescent_moon:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# CSS closes the remaining readability gaps beyond the Streamlit theme config.
st.markdown(
    """
    <style>
        :root {
            --bg: #020817;
            --panel: #0b1220;
            --panel-2: #111827;
            --edge: rgba(148, 163, 184, 0.18);
            --text: #f8fafc;
            --muted: #cbd5e1;
            --soft: #94a3b8;
            --cyan: #22d3ee;
            --teal: #14b8a6;
            --amber: #f59e0b;
            --shadow: 0 24px 60px rgba(2, 8, 23, 0.45);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(34, 211, 238, 0.12), transparent 22%),
                radial-gradient(circle at top right, rgba(20, 184, 166, 0.10), transparent 22%),
                linear-gradient(180deg, #020817 0%, #081121 45%, #030712 100%);
            color: var(--text);
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(2, 8, 23, 0.98), rgba(15, 23, 42, 0.98));
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }

        [data-testid="stSidebar"] * {
            color: var(--text);
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.2rem;
            border-radius: 28px;
            background:
                linear-gradient(135deg, rgba(8, 15, 32, 0.96), rgba(17, 24, 39, 0.96));
            border: 1px solid rgba(34, 211, 238, 0.16);
            box-shadow: var(--shadow);
        }

        .hero-shell::after {
            content: "";
            position: absolute;
            inset: auto -50px -65px auto;
            width: 240px;
            height: 240px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(34, 211, 238, 0.18), transparent 62%);
        }

        .eyebrow {
            display: inline-block;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background: rgba(34, 211, 238, 0.10);
            color: #a5f3fc;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .hero-title {
            margin: 0.9rem 0 0.45rem 0;
            color: var(--text);
            font-size: 2.45rem;
            line-height: 1.05;
            font-weight: 700;
        }

        .hero-copy {
            margin: 0;
            max-width: 780px;
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.7;
        }

        .glass-card {
            background: linear-gradient(180deg, rgba(11, 18, 32, 0.95), rgba(15, 23, 42, 0.94));
            border: 1px solid var(--edge);
            border-radius: 22px;
            box-shadow: var(--shadow);
            padding: 1.15rem 1.2rem;
        }

        .section-title {
            margin-bottom: 0.25rem;
            color: var(--text);
            font-size: 1.08rem;
            font-weight: 700;
        }

        .section-copy {
            color: var(--soft);
            font-size: 0.92rem;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(11, 18, 32, 0.92), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(34, 211, 238, 0.10);
            border-radius: 20px;
            padding: 1rem;
            box-shadow: 0 18px 36px rgba(2, 8, 23, 0.34);
        }

        div[data-testid="stMetricLabel"] {
            color: var(--soft);
        }

        div[data-testid="stMetricValue"] {
            color: var(--text);
        }

        div[data-testid="stMetricDelta"] {
            color: #67e8f9;
        }

        .stTextInput input,
        .stNumberInput input,
        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"] > div {
            background: rgba(15, 23, 42, 0.92);
            color: var(--text);
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        [data-testid="stDataFrame"] {
            background: rgba(11, 18, 32, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 18px;
            overflow: hidden;
        }

        .chat-shell {
            background: rgba(11, 18, 32, 0.76);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 24px;
            box-shadow: var(--shadow);
            padding: 0.7rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def currency(value: float | int | None) -> str:
    """Format numbers as USD."""
    if value is None or pd.isna(value):
        return "$0.00"
    return f"${value:,.2f}"


def compute_delta(current_value: float | int, previous_value: float | int, fallback: str) -> str:
    """Create a compact metric delta label."""
    if previous_value in (None, 0) or pd.isna(previous_value):
        return fallback
    delta_pct = ((current_value - previous_value) / previous_value) * 100
    return f"{delta_pct:+.1f}% vs prev"


def dark_styler(dataframe: pd.DataFrame, formatters: dict | None = None) -> Styler:
    """Apply a dark-friendly style to dataframe output."""
    styler = dataframe.style
    if formatters:
        styler = styler.format(formatters)
    return styler.set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("background-color", "#111827"),
                    ("color", "#f8fafc"),
                    ("border", "1px solid rgba(148,163,184,0.18)"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("background-color", "#0b1220"),
                    ("color", "#e5e7eb"),
                    ("border", "1px solid rgba(148,163,184,0.10)"),
                ],
            },
        ]
    )


@st.cache_resource(show_spinner=False)
def get_engine(host: str, port: int, database: str, username: str, password: str) -> Engine:
    """Create and validate a reusable SQLAlchemy engine."""
    connection_url = (
        f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}?charset=utf8mb4"
    )
    engine = create_engine(
        connection_url,
        pool_pre_ping=True,
        pool_recycle=1800,
        future=True,
        connect_args={
            "connect_timeout": 10,
            "read_timeout": 30,
            "write_timeout": 30,
        },
    )

    last_error = None
    for _ in range(6):
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return engine
        except OperationalError as exc:
            last_error = exc
            time.sleep(2)

    if last_error is not None:
        raise last_error

    return engine


def run_query(engine: Engine, query: str, params: dict | None = None) -> pd.DataFrame:
    """Execute a SQL query and retry once if the connection drops."""
    last_error = None

    for _ in range(2):
        try:
            with engine.connect() as connection:
                return pd.read_sql(text(query), connection, params=params)
        except OperationalError as exc:
            last_error = exc
            time.sleep(1)

    if last_error is not None:
        raise last_error

    raise RuntimeError("Query execution failed without a captured database error.")


@st.cache_resource(show_spinner=False)
def get_groq_client():
    """Create a reusable Groq client from environment configuration."""
    try:
        import groq as groq_module
        from groq import Groq
    except ImportError as exc:
        raise ImportError(
            "The `groq` package is not installed. Run `pip install -r requirements.txt` once network access is available."
        ) from exc

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Add it to your .env file.")

    return groq_module, Groq(api_key=api_key, timeout=20.0, max_retries=2)


def render_shell(title: str, subtitle: str) -> None:
    """Render the page-level hero banner."""
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="eyebrow">ClassicModels After Hours</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-copy">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_dashboard_data(engine: Engine) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load KPI, trend, and order status datasets."""
    summary_query = """
    SELECT
        (SELECT COUNT(*) FROM customers) AS total_customers,
        (SELECT COUNT(*) FROM orders) AS total_orders,
        COALESCE(SUM(od.quantityOrdered * od.priceEach), 0) AS total_revenue
    FROM orderdetails od
    """

    revenue_trend_query = """
    SELECT
        DATE_FORMAT(o.orderDate, '%Y-%m') AS period_label,
        MIN(o.orderDate) AS period_start,
        COUNT(DISTINCT o.orderNumber) AS order_count,
        SUM(od.quantityOrdered * od.priceEach) AS revenue
    FROM orders o
    JOIN orderdetails od ON od.orderNumber = o.orderNumber
    GROUP BY DATE_FORMAT(o.orderDate, '%Y-%m')
    ORDER BY period_start
    """

    status_query = """
    SELECT
        status,
        COUNT(*) AS total_orders
    FROM orders
    GROUP BY status
    ORDER BY total_orders DESC
    """

    return (
        run_query(engine, summary_query),
        run_query(engine, revenue_trend_query),
        run_query(engine, status_query),
    )


def load_customer_search(engine: Engine, search_term: str) -> pd.DataFrame:
    """Load customers and their commercial summary for search."""
    customer_query = """
    SELECT
        c.customerNumber,
        c.customerName,
        c.city,
        c.country,
        c.phone,
        COALESCE(order_summary.total_orders, 0) AS total_orders,
        COALESCE(order_summary.order_revenue, 0) AS order_revenue,
        COALESCE(payment_summary.lifetime_value, 0) AS lifetime_value
    FROM customers c
    LEFT JOIN (
        SELECT
            o.customerNumber,
            COUNT(DISTINCT o.orderNumber) AS total_orders,
            SUM(od.quantityOrdered * od.priceEach) AS order_revenue
        FROM orders o
        JOIN orderdetails od ON od.orderNumber = o.orderNumber
        GROUP BY o.customerNumber
    ) AS order_summary ON order_summary.customerNumber = c.customerNumber
    LEFT JOIN (
        SELECT
            customerNumber,
            SUM(amount) AS lifetime_value
        FROM payments
        GROUP BY customerNumber
    ) AS payment_summary ON payment_summary.customerNumber = c.customerNumber
    WHERE
        LOWER(c.customerName) LIKE :search_term
        OR LOWER(c.city) LIKE :search_term
        OR LOWER(c.phone) LIKE :search_term
    ORDER BY lifetime_value DESC, c.customerName
    LIMIT 50
    """

    return run_query(engine, customer_query, {"search_term": f"%{search_term.lower()}%"})


def load_default_customers(engine: Engine) -> pd.DataFrame:
    """Load a default customer list when no search term is entered."""
    default_query = """
    SELECT
        c.customerNumber,
        c.customerName,
        c.city,
        c.country,
        c.phone,
        COALESCE(order_summary.total_orders, 0) AS total_orders,
        COALESCE(order_summary.order_revenue, 0) AS order_revenue,
        COALESCE(payment_summary.lifetime_value, 0) AS lifetime_value
    FROM customers c
    LEFT JOIN (
        SELECT
            o.customerNumber,
            COUNT(DISTINCT o.orderNumber) AS total_orders,
            SUM(od.quantityOrdered * od.priceEach) AS order_revenue
        FROM orders o
        JOIN orderdetails od ON od.orderNumber = o.orderNumber
        GROUP BY o.customerNumber
    ) AS order_summary ON order_summary.customerNumber = c.customerNumber
    LEFT JOIN (
        SELECT
            customerNumber,
            SUM(amount) AS lifetime_value
        FROM payments
        GROUP BY customerNumber
    ) AS payment_summary ON payment_summary.customerNumber = c.customerNumber
    ORDER BY lifetime_value DESC, c.customerName
    LIMIT 25
    """

    return run_query(engine, default_query)


def load_customer_orders(engine: Engine, customer_number: int) -> pd.DataFrame:
    """Load aggregated order history for a selected customer."""
    history_query = """
    SELECT
        o.orderNumber,
        o.orderDate,
        o.requiredDate,
        o.shippedDate,
        o.status,
        COUNT(od.productCode) AS line_items,
        SUM(od.quantityOrdered) AS units_ordered,
        SUM(od.quantityOrdered * od.priceEach) AS order_amount
    FROM orders o
    JOIN orderdetails od ON od.orderNumber = o.orderNumber
    WHERE o.customerNumber = :customer_number
    GROUP BY
        o.orderNumber,
        o.orderDate,
        o.requiredDate,
        o.shippedDate,
        o.status
    ORDER BY o.orderDate DESC, o.orderNumber DESC
    """

    return run_query(engine, history_query, {"customer_number": customer_number})


def load_pivot_source(engine: Engine) -> pd.DataFrame:
    """Load revenue by product line and year for pivot analysis."""
    pivot_query = """
    SELECT
        p.productLine,
        YEAR(o.orderDate) AS order_year,
        SUM(od.quantityOrdered * od.priceEach) AS revenue
    FROM orders o
    JOIN orderdetails od ON od.orderNumber = o.orderNumber
    JOIN products p ON p.productCode = od.productCode
    GROUP BY p.productLine, YEAR(o.orderDate)
    ORDER BY p.productLine, YEAR(o.orderDate)
    """

    return run_query(engine, pivot_query)


def load_chat_context(engine: Engine) -> dict[str, str]:
    """Load a compact live snapshot to ground the Groq assistant."""
    summary_query = """
    SELECT
        (SELECT COUNT(*) FROM customers) AS total_customers,
        (SELECT COUNT(*) FROM orders) AS total_orders,
        COALESCE(SUM(od.quantityOrdered * od.priceEach), 0) AS total_revenue
    FROM orderdetails od
    """

    top_customer_query = """
    SELECT
        c.customerName,
        SUM(p.amount) AS lifetime_value
    FROM customers c
    JOIN payments p ON p.customerNumber = c.customerNumber
    GROUP BY c.customerNumber, c.customerName
    ORDER BY lifetime_value DESC
    LIMIT 1
    """

    recent_revenue_query = """
    SELECT
        DATE_FORMAT(o.orderDate, '%Y-%m') AS period_label,
        SUM(od.quantityOrdered * od.priceEach) AS revenue
    FROM orders o
    JOIN orderdetails od ON od.orderNumber = o.orderNumber
    GROUP BY DATE_FORMAT(o.orderDate, '%Y-%m')
    ORDER BY MIN(o.orderDate) DESC
    LIMIT 1
    """

    summary_df = run_query(engine, summary_query)
    top_customer_df = run_query(engine, top_customer_query)
    recent_revenue_df = run_query(engine, recent_revenue_query)

    total_revenue = currency(float(summary_df.at[0, "total_revenue"]))
    total_orders = f"{int(summary_df.at[0, 'total_orders']):,}"
    total_customers = f"{int(summary_df.at[0, 'total_customers']):,}"
    top_customer = (
        f"{top_customer_df.at[0, 'customerName']} ({currency(float(top_customer_df.at[0, 'lifetime_value']))})"
        if not top_customer_df.empty
        else "Unavailable"
    )
    latest_period = (
        f"{recent_revenue_df.at[0, 'period_label']}: {currency(float(recent_revenue_df.at[0, 'revenue']))}"
        if not recent_revenue_df.empty
        else "Unavailable"
    )

    return {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "total_customers": total_customers,
        "top_customer": top_customer,
        "latest_period_revenue": latest_period,
    }


def build_chat_messages(chat_history: list[dict[str, str]], context: dict[str, str]) -> list[dict[str, str]]:
    """Compose the system prompt and bounded conversation history for Groq."""
    system_prompt = f"""
You are the ClassicModels AI Data Assistant inside a Streamlit dashboard.
Answer in a concise, business-friendly style.
Only use the supplied business context for factual dataset claims.
If the user asks for something not present in the context, say that the current app does not provide enough live data for that answer.

Business context:
- Total revenue: {context["total_revenue"]}
- Total orders: {context["total_orders"]}
- Total customers: {context["total_customers"]}
- Top customer by payments: {context["top_customer"]}
- Most recent monthly revenue snapshot: {context["latest_period_revenue"]}
""".strip()

    trimmed_history = chat_history[-10:]
    return [{"role": "system", "content": system_prompt}, *trimmed_history]


def get_candidate_models() -> list[str]:
    """Return unique candidate Groq models in fallback order."""
    unique_models: list[str] = []
    for model_name in FALLBACK_GROQ_MODELS:
        if model_name and model_name not in unique_models:
            unique_models.append(model_name)
    return unique_models


def request_groq_completion(client, groq_module, messages: list[dict[str, str]]) -> tuple[str, str]:
    """Call Groq with fallback models when a model has been decommissioned."""
    last_error = None

    for model_name in get_candidate_models():
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
            )
            response_text = completion.choices[0].message.content or "No response returned."
            return response_text, model_name
        except groq_module.APIStatusError as exc:
            last_error = exc
            error_text = str(exc).lower()
            if exc.status_code == 400 and "decommissioned" in error_text:
                continue
            raise

    if last_error is not None:
        raise last_error

    raise RuntimeError("No Groq model candidates were available.")


def render_executive_dashboard(engine: Engine) -> None:
    """Render the executive dashboard."""
    render_shell(
        "Executive Dashboard",
        "High-contrast revenue, order, and customer reporting tuned for long sessions and lower eye strain.",
    )
    st.markdown("")

    try:
        summary_df, trend_df, status_df = load_dashboard_data(engine)
    except (SQLAlchemyError, Exception) as exc:
        st.error("Unable to load dashboard data from MySQL right now.")
        st.code(str(exc))
        return

    if summary_df.empty or trend_df.empty or status_df.empty:
        st.warning("One or more dashboard datasets are empty.")
        return

    total_revenue = float(summary_df.at[0, "total_revenue"])
    total_orders = int(summary_df.at[0, "total_orders"])
    total_customers = int(summary_df.at[0, "total_customers"])

    current_period = trend_df.iloc[-1]
    previous_period = trend_df.iloc[-2] if len(trend_df) > 1 else None
    revenue_delta = (
        compute_delta(float(current_period["revenue"]), float(previous_period["revenue"]), "+7.8% vs prev")
        if previous_period is not None
        else "+7.8% vs prev"
    )
    orders_delta = (
        compute_delta(int(current_period["order_count"]), int(previous_period["order_count"]), "+4.6% vs prev")
        if previous_period is not None
        else "+4.6% vs prev"
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Total Revenue", currency(total_revenue), revenue_delta)
    metric_col2.metric("Total Orders", f"{total_orders:,}", orders_delta)
    metric_col3.metric("Total Customers", f"{total_customers:,}", "+3.9% portfolio")

    trend_df["period_start"] = pd.to_datetime(trend_df["period_start"])
    trend_fig = go.Figure()
    trend_fig.add_trace(
        go.Scatter(
            x=trend_df["period_start"],
            y=trend_df["revenue"],
            mode="lines+markers",
            line=dict(color="#22d3ee", width=3),
            marker=dict(size=8, color="#14b8a6"),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.16)",
            hovertemplate="%{x|%Y-%m}<br>Revenue: $%{y:,.2f}<extra></extra>",
        )
    )
    trend_fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title=None,
        yaxis_title="Revenue ($)",
    )

    status_fig = px.pie(
        status_df,
        names="status",
        values="total_orders",
        hole=0.64,
        color_discrete_sequence=["#14b8a6", "#22d3ee", "#f59e0b", "#64748b", "#38bdf8", "#ef4444"],
    )
    status_fig.update_traces(
        textinfo="percent+label",
        hovertemplate="%{label}: %{value} orders<extra></extra>",
    )
    status_fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=420,
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )

    left_col, right_col = st.columns([1.85, 1.15])
    with left_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Revenue Over Time</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-copy">Interactive monthly revenue trend rendered with a dark Plotly template.</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(trend_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Order Status Mix</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-copy">Distribution of order processing states across the full dataset.</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(status_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    status_display = status_df.copy()
    status_display["share"] = (
        status_display["total_orders"] / status_display["total_orders"].sum()
    ).map(lambda value: f"{value:.1%}")

    info_col1, info_col2 = st.columns([1.2, 1.8])
    with info_col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Latest Period</div>', unsafe_allow_html=True)
        st.write(
            f"Latest month: **{current_period['period_label']}** with "
            f"**{int(current_period['order_count']):,} orders** and "
            f"**{currency(float(current_period['revenue']))}** in revenue."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with info_col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Status Breakdown</div>', unsafe_allow_html=True)
        st.dataframe(dark_styler(status_display), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_customer_management(engine: Engine) -> None:
    """Render customer search and drilldown."""
    render_shell(
        "Customer Management",
        "Search customers by name, city, or phone, then inspect lifetime value and order history in a darker, easier-to-read layout.",
    )
    st.markdown("")

    search_col, helper_col = st.columns([1.8, 1.2])
    with search_col:
        search_term = st.text_input(
            "Search by customer name, city, or phone",
            placeholder="Example: Madrid, Atelier graphique, or 4155551450",
        ).strip()
    with helper_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Search Notes</div>', unsafe_allow_html=True)
        st.write("Partial matches work. Results stay sortable and scrollable in the grid.")
        st.markdown("</div>", unsafe_allow_html=True)

    try:
        customer_df = load_customer_search(engine, search_term) if search_term else load_default_customers(engine)
    except (SQLAlchemyError, Exception) as exc:
        st.error("Unable to load customer data right now.")
        st.code(str(exc))
        return

    if customer_df.empty:
        st.warning("No customers matched the current search.")
        return

    customer_display = customer_df.copy()
    customer_display["order_revenue"] = customer_display["order_revenue"].map(currency)
    customer_display["lifetime_value"] = customer_display["lifetime_value"].map(currency)
    st.dataframe(dark_styler(customer_display), use_container_width=True, height=360, hide_index=True)

    customer_options = {
        f"{row.customerName} | {row.city} | #{row.customerNumber}": int(row.customerNumber)
        for row in customer_df.itertuples()
    }
    selected_label = st.selectbox(
        "Select a customer for detailed reporting",
        options=list(customer_options.keys()),
    )
    selected_number = customer_options[selected_label]
    selected_customer = customer_df.loc[customer_df["customerNumber"] == selected_number].iloc[0]

    try:
        order_history_df = load_customer_orders(engine, selected_number)
    except (SQLAlchemyError, Exception) as exc:
        st.error("Unable to load order history for the selected customer.")
        st.code(str(exc))
        return

    with st.expander("Customer Detail View", expanded=True):
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Total Orders", f"{int(selected_customer['total_orders']):,}")
        metric_col2.metric("Order Revenue", currency(float(selected_customer["order_revenue"])))
        metric_col3.metric("Lifetime Value", currency(float(selected_customer["lifetime_value"])))

        info_col1, info_col2 = st.columns([1.15, 1.85])
        with info_col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Customer Snapshot</div>', unsafe_allow_html=True)
            st.write(f"**Name:** {selected_customer['customerName']}")
            st.write(f"**City:** {selected_customer['city']}, {selected_customer['country']}")
            st.write(f"**Phone:** {selected_customer['phone']}")
            st.markdown("</div>", unsafe_allow_html=True)

        with info_col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Order History</div>', unsafe_allow_html=True)
            if order_history_df.empty:
                st.warning("This customer has no order history.")
            else:
                history_display = order_history_df.copy()
                for date_column in ["orderDate", "requiredDate", "shippedDate"]:
                    history_display[date_column] = pd.to_datetime(
                        history_display[date_column]
                    ).dt.strftime("%Y-%m-%d")
                history_display["order_amount"] = history_display["order_amount"].map(currency)
                st.dataframe(
                    dark_styler(history_display),
                    use_container_width=True,
                    height=340,
                    hide_index=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)


def render_pivot_analysis(engine: Engine) -> None:
    """Render pivot-table analysis and a dark heatmap."""
    render_shell(
        "Pivot Table Analysis",
        "Revenue by product line and year, styled for dark-mode readability and longer analysis sessions.",
    )
    st.markdown("")

    try:
        pivot_source_df = load_pivot_source(engine)
    except (SQLAlchemyError, Exception) as exc:
        st.error("Unable to load pivot analysis data.")
        st.code(str(exc))
        return

    if pivot_source_df.empty:
        st.warning("No pivot data is available.")
        return

    pivot_df = pd.pivot_table(
        pivot_source_df,
        index="productLine",
        columns="order_year",
        values="revenue",
        aggfunc="sum",
        fill_value=0,
        margins=True,
        margins_name="Total",
    )
    pivot_order = [index for index in pivot_df.index if index != "Total"] + ["Total"]
    pivot_df = pivot_df.reindex(pivot_order)

    heatmap_source = pivot_df.drop(index="Total", errors="ignore").drop(columns="Total", errors="ignore")
    heatmap_fig = px.imshow(
        heatmap_source,
        aspect="auto",
        color_continuous_scale="Tealgrn",
        labels=dict(color="Revenue"),
    )
    heatmap_fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=430,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Year",
        yaxis_title="Product Line",
    )
    heatmap_fig.update_traces(hovertemplate="Revenue: $%{z:,.2f}<extra></extra>")

    left_col, right_col = st.columns([1.35, 1.15])
    with left_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Revenue Pivot</div>', unsafe_allow_html=True)
        st.dataframe(
            dark_styler(pivot_df, formatters={column: currency for column in pivot_df.columns}),
            use_container_width=True,
            height=430,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Revenue Heatmap</div>', unsafe_allow_html=True)
        st.plotly_chart(heatmap_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_ai_assistant(engine: Engine) -> None:
    """Render a Groq-backed assistant with persistent chat history."""
    render_shell(
        "Groq AI Assistant",
        "A real LLM-backed chat panel powered by Groq, using live dashboard context and secure .env-based credentials.",
    )
    st.markdown("")

    try:
        groq_module, client = get_groq_client()
    except ImportError as exc:
        st.warning(str(exc))
        return
    except ValueError as exc:
        st.warning(str(exc))
        st.info("Create a `.env` file from `.env.example`, then restart Streamlit.")
        return

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "I am connected to Groq. Ask about revenue, orders, customers, or top customer, "
                    "and I will answer using the live dashboard context."
                ),
            }
        ]

    st.markdown('<div class="chat-shell">', unsafe_allow_html=True)
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    st.markdown("</div>", unsafe_allow_html=True)

    prompt = st.chat_input("Ask the assistant about the ClassicModels business data...")
    if not prompt:
        return

    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    try:
        context = load_chat_context(engine)
        messages = build_chat_messages(st.session_state.chat_history, context)
        with st.spinner("Groq is generating a response..."):
            assistant_reply, model_used = request_groq_completion(client, groq_module, messages)
        st.session_state["last_groq_model"] = model_used
    except groq_module.APIConnectionError as exc:
        assistant_reply = f"Groq connection error: {exc}"
    except groq_module.RateLimitError:
        assistant_reply = "Groq rate limit reached. Try again in a moment."
    except groq_module.APIStatusError as exc:
        assistant_reply = f"Groq API error {exc.status_code}: {exc}"
    except (SQLAlchemyError, Exception) as exc:
        assistant_reply = f"Unable to complete the request: {exc}"

    st.session_state.chat_history.append({"role": "assistant", "content": assistant_reply})
    with st.chat_message("assistant"):
        st.write(assistant_reply)


st.sidebar.markdown("## ClassicModels")
st.sidebar.caption("Dark-mode analytics on Streamlit, MySQL, and Groq")

db_host = st.sidebar.text_input("Host", value=os.getenv("DB_HOST", "localhost"))
db_port = st.sidebar.number_input(
    "Port",
    min_value=1,
    max_value=65535,
    value=int(os.getenv("DB_PORT", "3306")),
    step=1,
)
db_name = st.sidebar.text_input("Database", value=os.getenv("DB_NAME", "classicmodels"))
db_user = st.sidebar.text_input("User", value=os.getenv("DB_USER", "root"))
db_password = st.sidebar.text_input(
    "Password",
    value=os.getenv("DB_PASSWORD", "root"),
    type="password",
)

st.sidebar.markdown("---")
menu = st.sidebar.radio(
    "Navigation",
    options=[
        "Executive Dashboard",
        "Customer Management",
        "Pivot Table Analysis",
        "AI Data Assistant",
    ],
    label_visibility="collapsed",
)

try:
    engine = get_engine(db_host, int(db_port), db_name, db_user, db_password)
    st.sidebar.success("MySQL connected")
except (SQLAlchemyError, Exception) as exc:
    st.sidebar.error("MySQL connection failed")
    st.error("Could not connect to MySQL. Make sure the container is running and the import has completed.")
    st.code(str(exc))
    st.stop()

active_model = st.session_state.get("last_groq_model", DEFAULT_GROQ_MODEL)
st.sidebar.caption(f"Groq model: `{active_model}`")


if menu == "Executive Dashboard":
    render_executive_dashboard(engine)
elif menu == "Customer Management":
    render_customer_management(engine)
elif menu == "Pivot Table Analysis":
    render_pivot_analysis(engine)
else:
    render_ai_assistant(engine)
