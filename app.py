"""Review Intelligence dashboard.

    streamlit run app.py

Reads only the small files in data/processed/, so it deploys to Streamlit
Community Cloud without the raw data or any model.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config

DATA = Path(__file__).parent / config.PROCESSED_DIR
MEMO = Path(__file__).parent / config.REPORTS_DIR / "insight_memo.md"

# Colour follows the app, never its rank, so PhonePe is the same blue everywhere.
APP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
              "#008a17", "#6a4ce2", "#ec4647"]
TYPE_COLORS = {"complaint": "#ec4647", "praise": "#008a17",
               "feature_request": "#6a4ce2", "mixed": "#9c9c9c", "other": "#c8c8c8"}
TYPE_LABELS = {"complaint": "Complaint", "praise": "Praise",
               "feature_request": "Feature request", "mixed": "Mixed", "other": "Other"}
SEQ_BLUE = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]

st.set_page_config(page_title="Review Intelligence", page_icon="📊", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    need = ["reviews", "themes", "app_theme", "app_weekly", "theme_weekly", "spikes"]
    missing = [n for n in need if not (DATA / f"{n}.parquet").exists()]
    if missing:
        return None
    d = {n: pd.read_parquet(DATA / f"{n}.parquet") for n in need}
    d["themes"]["type_label"] = d["themes"]["type"].map(TYPE_LABELS)
    return d


def style(fig, height=380, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13), hoverlabel=dict(font_size=13),
        legend=dict(orientation="h", y=1.08, x=0, title=None) if legend else None,
        showlegend=legend)
    fig.update_xaxes(showgrid=False, linecolor="rgba(128,128,128,.4)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.15)", zeroline=False)
    return fig


d = load()
if d is None:
    st.title("Review Intelligence")
    st.warning("No processed data yet. Run `python -m src.pipeline --collect` first, "
               "then reload this page.")
    st.stop()

reviews, themes, at = d["reviews"], d["themes"], d["app_theme"]
aw, tw, spikes = d["app_weekly"], d["theme_weekly"], d["spikes"]
apps = sorted(reviews["app"].unique(), key=lambda a: list(config.APPS).index(a)
              if a in config.APPS else 99)
color_map = {a: APP_COLORS[i % len(APP_COLORS)] for i, a in enumerate(apps)}
theme_name = themes.set_index("theme_id")["name"].to_dict()

# ------------------------------------------------------------------ header and filters
st.title(f"Review Intelligence: {config.CATEGORY} apps")
st.caption(f"{len(reviews):,} Play Store reviews from {reviews['at'].min():%d %b %Y} "
           f"to {reviews['at'].max():%d %b %Y}, grouped into "
           f"{(themes['theme_id'] != -1).sum()} themes.")

f1, f2 = st.columns([3, 2])
sel_apps = f1.multiselect("Apps", apps, default=apps)
weeks = sorted(reviews["week"].unique())
w0, w1 = f2.select_slider("Weeks", options=weeks, value=(weeks[0], weeks[-1]),
                          format_func=lambda w: pd.Timestamp(w).strftime("%d %b"))
if not sel_apps:
    st.info("Pick at least one app.")
    st.stop()

R = reviews[reviews["app"].isin(sel_apps) & reviews["week"].between(w0, w1)]
AW = aw[aw["app"].isin(sel_apps) & aw["week"].between(w0, w1)]
SP = spikes[spikes["app"].isin(sel_apps) & spikes["week"].between(w0, w1)]

tabs = st.tabs(["Overview", "Theme rankings", "Competitor comparison",
                "Trends and spikes", "Read reviews", "Insight memo"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    cols = st.columns(len(sel_apps))
    for c, app in zip(cols, sel_apps):
        g = R[R["app"] == app]
        if g.empty:
            continue
        c.metric(app, f"{g['score'].mean():.2f} ★",
                 help="Average star rating of the reviews in the selected weeks")
        c.caption(f"{len(g):,} reviews · {(g['sentiment'] == 'negative').mean():.0%} "
                  f"are 1 to 2 stars")

    left, right = st.columns([3, 2])
    with left:
        fig = px.line(AW, x="week", y="avg_rating", color="app", markers=True,
                      color_discrete_map=color_map, category_orders={"app": sel_apps},
                      labels={"week": "", "avg_rating": "Average rating", "app": "App"},
                      title="Average rating per week")
        fig.update_traces(line_width=2, marker_size=8,
                          hovertemplate="%{x|%d %b}: %{y:.2f} ★")
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        st.subheader("Alerts")
        cs = SP[SP["type"] == "complaint"].head(8)
        if cs.empty:
            st.success("No complaint theme spiked in the selected weeks.")
        for _, s in cs.iterrows():
            upd = f" · right after **v{s.top_version}**" if s.after_update else ""
            st.markdown(f"⚠️ **{s.app}**: *{s['name']}* rose to **{s.share:.1%}** of "
                        f"reviews, week of {s.week:%d %b} (usual {s.baseline:.1%}){upd}")

    st.subheader("Biggest complaint per app")
    top = (at[(at["type"] == "complaint") & at["app"].isin(sel_apps)]
           .sort_values("priority", ascending=False).groupby("app").head(1))
    st.dataframe(
        top[["app", "name", "share", "avg_rating", "vs_competitors", "growth"]]
        .rename(columns={"app": "App", "name": "Theme", "share": "Share of reviews",
                         "avg_rating": "Avg rating", "vs_competitors": "vs competitors",
                         "growth": "Change, last 4 weeks"}),
        hide_index=True, width="stretch",
        column_config={"Share of reviews": st.column_config.NumberColumn(format="percent"),
                       "Avg rating": st.column_config.NumberColumn(format="%.1f ★"),
                       "vs competitors": st.column_config.NumberColumn(format="%.1fx"),
                       "Change, last 4 weeks": st.column_config.NumberColumn(format="percent")})

# ------------------------------------------------------------------ rankings
with tabs[1]:
    c1, c2, c3 = st.columns([2, 3, 1])
    app_pick = c1.selectbox("App", ["All selected apps"] + sel_apps)
    type_pick = c2.multiselect("Theme type", list(TYPE_LABELS.values())[:4],
                               default=list(TYPE_LABELS.values())[:4])
    top_n = c3.number_input("Show", 5, 40, 15)
    base = R if app_pick == "All selected apps" else R[R["app"] == app_pick]
    rank = (base[base["theme_id"] != -1].groupby("theme_id")
            .agg(count=("reviewId", "size"), avg_rating=("score", "mean"))
            .reset_index().merge(themes[["theme_id", "name", "type_label", "summary",
                                         "severity"]], on="theme_id"))
    rank["share"] = rank["count"] / max(len(base), 1)
    rank = rank[rank["type_label"].isin(type_pick)].nlargest(int(top_n), "count")
    fig = px.bar(rank.sort_values("count"), x="share", y="name", orientation="h",
                 color="type_label", color_discrete_map={TYPE_LABELS[k]: v
                                                         for k, v in TYPE_COLORS.items()},
                 custom_data=["count", "avg_rating", "summary"],
                 labels={"share": "Share of reviews", "name": "", "type_label": "Type"},
                 title=f"Top themes: {app_pick}")
    fig.update_traces(marker_cornerradius=4,
                      hovertemplate="<b>%{y}</b><br>%{x:.1%} of reviews (%{customdata[0]:,})"
                                    "<br>avg %{customdata[1]:.1f} ★<br>%{customdata[2]}"
                                    "<extra></extra>")
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(bargap=0.25, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(style(fig, height=max(320, 30 * len(rank) + 80)),
                    width="stretch")
    st.dataframe(rank.sort_values("count", ascending=False)[
        ["name", "type_label", "count", "share", "avg_rating", "severity", "summary"]],
        hide_index=True, width="stretch",
        column_config={"share": st.column_config.NumberColumn(format="percent"),
                       "avg_rating": st.column_config.NumberColumn(format="%.1f ★")})

# ------------------------------------------------------------------ comparison
with tabs[2]:
    st.markdown("How often each complaint comes up at each app. Darker means a bigger "
                "share of that app's reviews.")
    kind = st.radio("Theme type", ["complaint", "praise", "feature_request"],
                    format_func=TYPE_LABELS.get, horizontal=True)
    sub = R[R["theme_id"] != -1].merge(themes[["theme_id", "type"]], on="theme_id")
    sub = sub[sub["type"] == kind]
    if sub.empty:
        st.info("No themes of this type for the selection.")
    else:
        totals = R.groupby("app").size()
        mat = (sub.groupby(["theme_id", "app"]).size().unstack(fill_value=0)
               .div(totals, axis=1).fillna(0))
        mat = mat.loc[mat.max(axis=1).sort_values(ascending=False).index[:15]]
        mat.index = [theme_name.get(t, t) for t in mat.index]
        mat = mat[[a for a in sel_apps if a in mat.columns]]
        fig = go.Figure(go.Heatmap(
            z=mat.values, x=mat.columns, y=mat.index, colorscale=SEQ_BLUE,
            xgap=2, ygap=2, colorbar=dict(title="Share", tickformat=".0%"),
            text=[[f"{v:.0%}" for v in row] for row in mat.values],
            texttemplate="%{text}", textfont_size=12,
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1%} of reviews<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, height=max(320, 34 * len(mat) + 80), legend=False),
                        width="stretch")

        st.markdown("**Where each app is unusually weak or strong** (its share of "
                    "this theme divided by the average share across all selected apps)")
        comp = at[at["app"].isin(sel_apps) & (at["type"] == kind) & (at["count"] >= 10)]
        comp = comp.sort_values("vs_competitors", ascending=False).groupby("app").head(3)
        st.dataframe(comp[["app", "name", "share", "vs_competitors"]]
                     .rename(columns={"app": "App", "name": "Theme", "share": "Share",
                                      "vs_competitors": "vs competitors"}),
                     hide_index=True, width="stretch",
                     column_config={"Share": st.column_config.NumberColumn(format="percent"),
                                    "vs competitors": st.column_config.NumberColumn(format="%.1fx")})

# ------------------------------------------------------------------ trends
with tabs[3]:
    opts = (themes[themes["theme_id"] != -1].sort_values("size", ascending=False))
    csp = SP[SP["type"] == "complaint"]
    default_id = int(csp.iloc[0]["theme_id"]) if len(csp) else int(opts.iloc[0]["theme_id"])
    tid = st.selectbox("Theme", opts["theme_id"].tolist(),
                       index=opts["theme_id"].tolist().index(default_id),
                       format_func=lambda t: f"{theme_name[t]}  ({TYPE_LABELS[themes.set_index('theme_id').at[t, 'type']]})")
    T = tw[(tw["theme_id"] == tid) & tw["app"].isin(sel_apps) & tw["week"].between(w0, w1)]
    fig = px.line(T, x="week", y="share", color="app", markers=True,
                  color_discrete_map=color_map, category_orders={"app": sel_apps},
                  custom_data=["count"],
                  labels={"week": "", "share": "Share of the app's reviews", "app": "App"},
                  title=f"{theme_name[tid]}: share of reviews per week")
    fig.update_traces(line_width=2, marker_size=8,
                      hovertemplate="%{y:.1%} (%{customdata[0]:.0f} reviews)")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    for _, s in SP[SP["theme_id"] == tid].iterrows():
        fig.add_annotation(x=s.week, y=s.share, text=f"v{s.top_version}" if s.after_update
                           else "spike", showarrow=True, arrowhead=0, ay=-30,
                           font=dict(size=11))
    st.plotly_chart(style(fig, height=420), width="stretch")

    st.subheader("All detected spikes")
    rule = (f"a binomial test gives p ≤ {config.SPIKE_P}" if config.SPIKE_METHOD == "binomial"
            else f"its share is {config.SPIKE_Z} standard deviations above normal")
    st.caption(f"A spike is a week where {rule}, the share is at least "
               f"{config.SPIKE_MIN_LIFT}x its previous {config.SPIKE_BASELINE_WEEKS}-week "
               f"average, and at least {config.SPIKE_MIN_REVIEWS} reviews are involved.")
    st.dataframe(SP[["week", "app", "name", "type", "count", "share", "baseline",
                     "top_version", "after_update"]]
                 .rename(columns={"week": "Week", "app": "App", "name": "Theme", "type": "Type",
                                  "count": "Reviews", "share": "Share", "baseline": "Usual share",
                                  "top_version": "Version", "after_update": "New version that week"}),
                 hide_index=True, width="stretch",
                 column_config={"Week": st.column_config.DateColumn(format="DD MMM YYYY"),
                                "Share": st.column_config.NumberColumn(format="percent"),
                                "Usual share": st.column_config.NumberColumn(format="percent")})

# ------------------------------------------------------------------ read reviews
with tabs[4]:
    c1, c2, c3 = st.columns([2, 3, 2])
    app_r = c1.selectbox("App ", sel_apps)
    sizes = R[R["app"] == app_r]["theme_id"].value_counts()
    tid_r = c2.selectbox("Theme ", sizes.index.tolist(),
                         format_func=lambda t: f"{theme_name.get(t, t)} ({sizes[t]:,})")
    stars = c3.multiselect("Stars", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    th = themes.set_index("theme_id").loc[tid_r]
    st.markdown(f"**{th['name']}** · {TYPE_LABELS[th['type']]}  \n{th['summary']}  \n"
                f"*Keywords:* {th['keywords']}")
    ex = R[(R["app"] == app_r) & (R["theme_id"] == tid_r) & R["score"].isin(stars)]
    ex = ex.sort_values(["thumbsUpCount", "at"], ascending=False).head(25)
    for _, r in ex.iterrows():
        tr = f"  \n*Original:* {r.content}" if r.lang == "hi" and r.text_en != r.content else ""
        st.markdown(f"{'★' * r.score}{'☆' * (5 - r.score)} · {r["at"]:%d %b %Y} · "
                    f"v{r.reviewCreatedVersion} · 👍 {r.thumbsUpCount}  \n{r.text_en}{tr}")
        st.divider()

# ------------------------------------------------------------------ memo
with tabs[5]:
    if MEMO.exists():
        st.markdown(MEMO.read_text(encoding="utf-8"))
        st.download_button("Download memo", MEMO.read_bytes(), "insight_memo.md")
    else:
        st.info("Run `python -m src.memo` to generate the memo.")

st.caption("Built from public Play Store reviews. Reviewer names are never collected.")
