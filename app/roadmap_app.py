"""My Study Space — Interactive Streamlit GUI for OULAD Early Warning."""
import glob
import os
import pandas as pd
import streamlit as st
from risk_page import DATA_ROOT, results, records, models, score, show

st.set_page_config(page_title="My Study Space", page_icon="🎓", layout="wide")
st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600&family=Nunito:wght@400;600;700&display=swap');
.stApp, .stApp p, .stApp li, .stApp input, .stApp button, .stApp label {font-family:'Nunito',sans-serif;}
.stApp h1, .stApp h2, .stApp h3 {font-family:'Fredoka',sans-serif; color:#312E81;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-radius:18px;}
[data-testid="stMetric"] {background:#EEF2FF; border-radius:14px; padding:14px 18px;}
.stButton button {border-radius:999px; padding:0.4rem 1.6rem;}
.hero {background:#4F46E5; border-radius:22px; padding:26px 30px; margin-bottom:18px;}
.hero h1 {color:#fff; margin:0; padding:0;}
.stApp .hero p {color:#E0E7FF; margin:6px 0 0;}
</style>""",
    unsafe_allow_html=True,
)


def hero(title, text):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading records...")
def table(name):
    hits = glob.glob(os.path.join(DATA_ROOT, "**", f"{name}.csv"), recursive=True)
    if not hits:
        st.error(
            f"{name}.csv not found under `{DATA_ROOT}`. Add the OULAD dataset (vjcalling/ouladdata)."
        )
        st.stop()
    return pd.read_csv(hits[0], na_values="?")


@st.cache_data(show_spinner="Reading your activity (about a minute)...")
def activity(sid):
    files = sorted(
        glob.glob(os.path.join(DATA_ROOT, "**", "studentVle*.csv"), recursive=True)
    )
    if not files:
        st.error(f"studentVle*.csv not found under `{DATA_ROOT}`.")
        st.stop()
    cols = list(pd.read_csv(files[0], nrows=0).columns)
    parts = []
    for f in files:
        head = "id_student" in pd.read_csv(f, nrows=0).columns
        for c in pd.read_csv(
            f,
            chunksize=500000,
            header=0 if head else None,
            names=None if head else cols,
        ):
            parts.append(c[c.id_student == sid])
    return pd.concat(parts)


def scores(sid, row):
    a = table("assessments")
    a = a[
        (a.code_module == row.code_module)
        & (a.code_presentation == row.code_presentation)
    ]
    every = table("studentAssessment").merge(a[["id_assessment"]], on="id_assessment")
    avg = every.groupby("id_assessment").score.mean().rename("class_average")
    out = a.merge(
        every[every.id_student == sid], on="id_assessment", how="left"
    ).merge(avg, on="id_assessment", how="left")
    out["name"] = out.assessment_type + " " + out.id_assessment.astype(str)
    return out


def weekly(sid, row):
    v = activity(sid)
    v = v[
        (v.code_module == row.code_module)
        & (v.code_presentation == row.code_presentation)
    ]
    return v.assign(week=v.date // 7).groupby("week").sum_click.sum()


def login():
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        hero("Hi student 👋", "Sign in to see your progress and what to work on next.")
        with st.container(border=True):
            text = st.text_input("Your student ID").strip()
            if st.button("Show my progress", type="primary"):
                if text.isdigit() and (table("studentInfo").id_student == int(text)).any():
                    st.session_state.sid = int(text)
                    st.rerun()
                st.error("No student has that ID. Check the number and try again.")
        st.caption("Anonymised historical OULAD records, not a real university login.")


def dashboard():
    hero("My progress", f"Course {row.code_module} {row.code_presentation}")
    s, clicks = scores(sid, row), weekly(sid, row)
    done = s.dropna(subset=["score"])
    a, b, c = st.columns(3)
    a.metric("Average score", f"{done.score.mean():.0f}" if len(done) else "None")
    b.metric("Assessments with a score", f"{len(done)} of {len(s)}")
    c.metric("Total clicks", f"{int(clicks.sum()):,}")
    with st.container(border=True):
        st.subheader("My scores and the class average")
        if len(done):
            st.bar_chart(
                done.set_index("name")[["score", "class_average"]],
                stack=False,
                color=["#4F46E5", "#A5B4FC"],
            )
        else:
            st.write("No scores recorded for this course.")
    with st.container(border=True):
        st.subheader("⭐ My strengths")
        strong = done[done.score > done.class_average]
        if strong.empty:
            st.write("No score above the class average yet.")
        for r in strong.nlargest(3, "score").itertuples():
            st.write(f"**{r.name}**: {r.score:.0f}, class average {r.class_average:.0f}")
    with st.container(border=True):
        st.subheader("My weekly activity")
        st.bar_chart(clicks, color="#14B8A6")


def risk():
    hero("My risk and next steps", f"Course {row.code_module} {row.code_presentation}")
    s, clicks = scores(sid, row), weekly(sid, row)
    with st.container(border=True):
        st.subheader("Am I at risk?")
        found = []
        for week in [20, 15, 10, 5]:
            found = [
                f
                for f in records(sid, week)
                if "ABCDEFG"[int(f[2][3:10].argmax())] * 3 == row.code_module
                and bool(f[2][31] > 0) == row.code_presentation.endswith("J")
            ]
            if found:
                break
        if not found:
            st.warning("No prediction is available for this course.")
        else:
            res = results()
            means = res[res.Week == week].groupby("Model")[["F1", "threshold"]].mean()
            name = means.F1.idxmax()
            _, xs, xt, mask = found[0]
            p = score(models(name, week), xs, xt, mask)
            if p >= means.threshold[name]:
                st.error("You are at risk. The steps below can help.")
            else:
                if (s.score < 40).any():
                    st.warning(
                        "The model does not predict failure, but you have a failed assessment. Act on the steps below."
                    )
                else:
                    st.success("The model does not predict that you are at risk.")
            st.progress(p, text=f"Risk score {p:.0%}, using data up to week {week}")
    failed = s[s.score < 40]
    missing = s[s.score.isna() & (s.assessment_type != "Exam")]
    weak = s[(s.score >= 40) & (s.score < s.class_average)]
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("What I failed")
        if failed.empty:
            st.write("No assessment below 40.")
        for r in failed.itertuples():
            st.write(f"**{r.name}**: {r.score:.0f} out of 100")
    with right.container(border=True):
        st.subheader("What to improve")
        for r in failed.itertuples():
            st.write(f"- Redo the material for {r.name}.")
        for r in missing.itertuples():
            st.write(f"- {r.name} has no score. Check it was submitted.")
        for r in weak.itertuples():
            st.write(f"- {r.name}: {r.score:.0f}, class average {r.class_average:.0f}.")
        quiet = 20 - sum(1 for w in clicks.index if 0 <= w < 20)
        if quiet:
            st.write(
                f"- Study every week: {quiet} of the first 20 weeks had no activity."
            )
        if failed.empty and missing.empty and weak.empty and not quiet:
            st.write("Nothing stands out.")


def early_warning_explorer():
    hero("Early Warning & Explainability", f"Student {sid} — Live Model Comparison")
    show(sid)


def plan():
    hero("My study roadmap", "Your weekly plan")
    with st.container(border=True):
        st.write("The roadmap team's plan will appear here.")


if "sid" not in st.session_state:
    st.navigation([st.Page(login, title="Sign in")]).run()
else:
    sid = st.session_state.sid
    nav = st.navigation(
        [
            st.Page(dashboard, title="My progress"),
            st.Page(risk, title="My risk"),
            st.Page(early_warning_explorer, title="Early warning explorer"),
            st.Page(plan, title="Study roadmap"),
        ]
    )
    info = table("studentInfo")
    rows = info[info.id_student == sid].reset_index(drop=True)
    st.sidebar.markdown(f"### Student {sid}")
    i = st.sidebar.selectbox(
        "Course",
        range(len(rows)),
        format_func=lambda idx: f"{rows.code_module[idx]} {rows.code_presentation[idx]}",
    )
    row = rows.loc[i]
    if st.sidebar.button("Sign out"):
        st.session_state.clear()
        st.rerun()
    nav.run()
