"""Explore the healthcare AI survey. Run with streamlit run streamlit_app.py."""

from threading import Lock

import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure


# Data loading and preparation
KAGGLE_CSV_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/IFRL-AWRI/"
    "usa-and-uk-healthcare-provider-survey-on-ai-use"
    "?dataset_version_number=2&file_name=Kaggle%20dataset.csv&raw=true"
)
COUNTRY = "Country of residence"
ROLE = "Professional role"
SPECIALTY = "Clinical specialty"
BARRIER = "Main barrier"
TASKS = "AI tasks"
FACILITATORS = "Facilitators"
ACCESS = "Access routes"
NONUSE = "Reported nonuse"
STATUS = "Use status"
RECENT_USERS = "Recent users"
NONUSERS = "Nonusers"

SOURCE_COLUMNS = {
    "Gender": "Gender",
    "Highest education level completed": "Education",
    "Years of work experience": "Work experience",
    "Employment sector within medicine/healthcare": ROLE,
    "Sex": "Sex",
    "Ethnicity simplified": "Ethnicity",
    "Country of residence": COUNTRY,
    "What is your primary clinical specialty/area?": SPECIALTY,
    "In the past 30 days, which types of AI have you used for work? (Select all that apply)": TASKS,
    "In the past 30 days, what has been the main factor LIMITING your use of AI tools at work? (Select one)": BARRIER,
    "What would make you MORE LIKELY to use AI at work? (Select up to 2)": FACILITATORS,
    "Where do you access AI tools for work? (Select all that apply)": ACCESS,
}

# Keep experience and education in ascending order and sort professions by frequency.
experience_order = ["1-2 years", "3-5 years", "6-10 years", "11-15 years", "16+ years"]
education_order = [
    "Secondary education",
    "High school diploma/A-levels",
    "Technical/community college",
    "Undergraduate degree",
    "Graduate degree",
    "Doctorate degree",
]

label_mapping = {
    "Documentation (AI scribes/ambient note drafting; summaries; after-visit instructions)": "Documentation",
    "Documentation (e.g., AI scribes/ambient note drafting, summaries, after-visit instructions)": "Documentation",
    "Clinical decision support (risk scores; alerts; recommendations)": "Clinical decision support",
    "Clinical decision support (risk scores, alerts, recommendations)": "Clinical decision support",
    "I have not used AI tools for work in the past 30 days": "Reported nonuse",
    "Not applicable; I do not use AI tools for work": "Reported nonuse",
}

short_facilitators = {
    "Proof of accuracy/safety for my tasks": "Proof of accuracy or safety",
    "Electronic Medical Records (EMR) integration": "EMR integration",
    "Nothing; I have no interest": "Nothing · no interest",
    "Nothing; I already use AI as much as I want": "Nothing · already use enough",
}

short_barriers = {
    "Concerned about accuracy/unreliable outputs": "Accuracy or reliability",
    "No access / not available in my workplace": "No workplace access",
    "Prefer not to use AI (personal preference)": "Prefer not to use AI",
    "Concerned about privacy/security (PHI)": "Privacy or security",
    "Lack of training / Not sure what to use": "Training or tool choice",
    "Not allowed by policy / compliance restrictions": "Policy restrictions",
    "Do not see a useful use case for my role": "No useful application in role",
    "Concerned about medico-legal risk": "Medico-legal risk",
    "Other reason/ not listed": "Other reason",
    "Not applicable; I used AI tools for work in the past 30 days and had no major limitations": "Used AI with no major limitations",
}

short_access = {
    "Personal tool/account (not employer-provided)": "Personal tool or account",
    "Employer-approved standalone tool": "Employer-approved standalone tool",
    "Integrated into EHR/work systems": "Integrated into EHR or work systems",
    "Other access method/not listed": "Other access method",
}


def split_choices(answer):
    # Replace complete labels first because examples contain commas.
    for original, short in label_mapping.items():
        answer = answer.replace(original, short)
    answer = answer.replace(" /", "/").replace("/ ", "/")
    return {choice.strip() for choice in answer.split(",")}


def option_flags(series):
    answers = series.dropna().map(split_choices)
    options = set()
    for choices in answers:
        options.update(choices)

    # Keep one row per respondent, even when they selected several options.
    table = pd.DataFrame(index=answers.index)
    for option in sorted(options):
        table[option] = answers.map(lambda choices: option in choices)
    return table


@st.cache_data
def load_survey():
    raw = pd.read_csv(KAGGLE_CSV_URL, dtype="string", keep_default_na=False)
    trimmed = raw.apply(lambda column: column.str.strip())
    clean = trimmed.replace("", pd.NA)
    clean = clean.dropna(how="all").dropna(axis=1, how="all")
    if len(clean) != 524 or set(clean.columns) != set(SOURCE_COLUMNS):
        raise ValueError("Unexpected survey size or columns.")

    clean = clean.rename(columns=SOURCE_COLUMNS)
    clean.index = pd.RangeIndex(1, len(clean) + 1, name="Respondent ID")
    demographics = clean.drop(columns=[TASKS, BARRIER, FACILITATORS, ACCESS])
    demographics["Gender"] = demographics["Gender"].replace(
        {
            "Woman (including Trans Female/Trans Woman)": "Woman",
            "Man (including Trans Male/Trans Man)": "Man",
            "Non-binary (would like to give more detail)": "Non-binary",
        }
    )

    demographics["Education"] = demographics["Education"].replace(
        {
            "Secondary education (e.g. GED/GCSE)": "Secondary education",
            "Undergraduate degree (BA/BSc/other)": "Undergraduate degree",
            "Graduate degree (MA/MSc/MPhil/other)": "Graduate degree",
            "Doctorate degree (PhD/other)": "Doctorate degree",
        }
    )

    demographics["Clinical specialty"] = demographics["Clinical specialty"].fillna("Missing")

    tasks = option_flags(clean[TASKS])
    # Align by respondent ID so skipped task answers keep a missing use status.
    recent = tasks.drop(columns=NONUSE).any(axis=1)
    demographics[STATUS] = recent.map({True: RECENT_USERS, False: NONUSERS})
    facilitators = option_flags(clean[FACILITATORS]).rename(columns=short_facilitators)
    access = option_flags(clean[ACCESS]).rename(columns=short_access)
    barriers = pd.get_dummies(clean[BARRIER].dropna().replace(short_barriers))
    for table, expected in [(tasks, 919), (facilitators, 1045), (access, 614)]:
        if table.sum().sum() != expected:
            raise ValueError(f"Expected {expected} selections. Check the survey labels.")
    return demographics, {
        TASKS: tasks,
        BARRIER: barriers[list(short_barriers.values())],
        FACILITATORS: facilitators,
        ACCESS: access[[*short_access.values(), NONUSE]],
    }


# Reusable summaries and charts
@st.cache_resource
def plot_lock():
    # Matplotlib shares rendering state across concurrent Streamlit sessions.
    return Lock()


def rate(count, eligible):
    if not eligible:
        return "No eligible answers"
    return f"{count}/{eligible} ({count / eligible:.1%})"


def show_chart(fig, title, counts):
    st.pyplot(fig, alt=f"{title} Expand View data for the counts.")
    with st.expander("View data"):
        st.dataframe(counts, placeholder="")


def small_groups(sizes):
    small = [f"{name} (n={n})" for name, n in sizes.items() if 0 < n < 10]
    if small:
        st.caption("Small group · Interpret results for 1–9 respondents with care. " + ", ".join(small))


# Short axis labels leave room for the results. View data retains the survey wording.
AXIS_LABELS = {
    "Literature search/summarization": "Literature search / summary",
    "Data analysis/quality improvement": "Data analysis / QI",
    "Imaging/diagnostics support": "Imaging / diagnostic support",
    "Coding/billing/prior authorization help": "Coding / billing / auth.",
    "Translation/language support": "Translation / language",
    "Patient messaging drafts": "Patient message drafts",
    "Other AI use/Not listed": "Other AI use",
    "Clear organizational policy": "Clear policy",
    "Integrated into EHR or work systems": "EHR / work systems",
    "Personal tool or account": "Personal tool / account",
    "Other access method": "Other access",
    "United Kingdom": "UK",
    "United States": "US",
}


def axis_label(name):
    return AXIS_LABELS.get(name, name)


def chart_axes(width, height):
    # Streamlit can report the wrong theme on first load. Keep labels on an opaque background.
    dark = st.context.theme.type == "dark"
    background = "#0e1117" if dark else "white"
    foreground = "#f1f3f7" if dark else "black"
    fig = Figure(figsize=(width, height), layout="constrained", facecolor=background)
    ax = fig.subplots()
    ax.set_facecolor(background)
    ax.tick_params(colors=foreground)
    return fig, ax, foreground


def draw_matrix(values, labels, *, pairs=False, width=6.1):
    height = 0.37 * len(values) + 1.65 if pairs else 0.48 * len(values) + 1.5
    fig, ax, _ = chart_axes(width, height)
    dark = st.context.theme.type == "dark"
    palette = sns.blend_palette(["#242f42", "#336cb3", "#a1d5ff"], as_cmap=True) if dark else "Blues"
    sns.heatmap(
        values,
        annot=labels,
        fmt="",
        cmap=palette,
        vmin=0,
        vmax=max(1, values.max().max()) if pairs else 1,
        cbar=False,
        linewidths=0 if pairs else 1,
        linecolor="#15171c" if dark else "white",
        ax=ax,
        annot_kws={"fontsize": 10},
        xticklabels=list(values.columns),
        yticklabels=list(values.index),
    )
    ax.tick_params(axis="both", labelsize=10, length=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    if pairs:
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    else:
        ax.xaxis.tick_top()
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    return fig


def percentage_labels(counts, shares):
    return counts.astype(str) + "\n" + shares.map("{:.1%}".format)


MAX_PAIRED_GROUPS = 6


def frequency_plot(counts, sizes):
    shares = counts.div(pd.Series(sizes), axis="columns").astype(float)
    if len(counts.columns) >= 3:
        labels = percentage_labels(counts, shares)
        names = counts.columns.str.replace("/", "/ ").str.wrap(10, break_long_words=False)
        shares.columns = names + [f"\n(n={sizes[name]})" for name in counts]
        shares.index = counts.index.map(axis_label).str.wrap(19)
        width = 8 if len(counts.columns) <= MAX_PAIRED_GROUPS else 12
        return draw_matrix(shares, labels.to_numpy(), width=width)

    # As in the notebook, give Seaborn one row per option and group.
    plot_data = shares.melt(ignore_index=False, var_name="Group", value_name="Share")
    legend = pd.Index([f"{axis_label(name)} (n={sizes[name]})" for name in counts])
    long_labels = any(len(label) > 20 for label in legend)
    height = 0.46 * len(counts) + (1.2 if long_labels else 0.6)
    fig, ax, foreground = chart_axes(6.1, height)
    colors = ["#749cff", "#ffa84d"] if st.context.theme.type == "dark" else ["royalblue", "darkorange"]
    sns.barplot(
        data=plot_data, x="Share", y=plot_data.index, hue="Group",
        palette=colors[:len(counts.columns)], errorbar=None, saturation=1, ax=ax,
    )
    for name, bars in zip(counts, ax.containers):
        labels = [f"{n} ({share:.1%})" for n, share in zip(counts[name], shares[name])]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=10, color=foreground)
    if len(counts.columns) == 1 and NONUSE in counts.index:
        ax.containers[0][counts.index.get_loc(NONUSE)].set_color("slategray")
    ax.set_yticks(range(len(counts)), counts.index.map(axis_label).str.wrap(22))
    ax.set(xlabel="", ylabel="", xticks=[], xlim=(0, max(0.1, shares.max().max() * 1.52)))
    ax.tick_params(length=0)
    ax.legend(
        labels=legend.str.wrap(38).tolist(),
        loc="lower left", bbox_to_anchor=(0, 1), ncol=1 if long_labels else len(legend),
        frameon=False, labelcolor=foreground, borderaxespad=0,
    )
    sns.despine(ax=ax, left=True, bottom=True)
    return fig


def frequencies(title, flags, groups, *, help_text=None):
    st.subheader(title, help=help_text, anchor=False)
    counts = {}
    sizes = {}
    for name, ids in groups.items():
        answers = flags.loc[flags.index.intersection(ids)]
        if answers.empty:
            message = "No respondents" if len(ids) == 0 else "No eligible answers"
            st.caption(f"{name} · {message}")
            continue
        sizes[name] = len(answers)
        counts[name] = answers.sum()
    if not counts:
        st.info("No eligible responses for this question.")
        return
    small_groups(sizes)
    counts = pd.DataFrame(counts)
    with plot_lock():
        fig = frequency_plot(counts, sizes)
        table = counts.rename(columns=lambda name: f"{axis_label(name)} (n={sizes[name]})")
        show_chart(fig, title, table)


def task_pairs(users):
    title = "Which tasks did users report together?"
    st.subheader(title, anchor=False)
    if users.empty:
        st.info("No recent AI users in the selected sample.")
        return
    if not users.sum(axis=1).ge(2).any():
        st.info("No respondents selected multiple tasks.")
        return
    st.caption(f"Number selecting both tasks across all {len(users)} selected recent users")
    small_groups({RECENT_USERS: len(users)})
    # Count each pair once, skipping comparisons of a task with itself.
    counts = pd.DataFrame(index=users.columns, columns=users.columns, dtype=float)
    for i, task in enumerate(users):
        for other in users.columns[:i]:
            counts.loc[task, other] = (users[task] & users[other]).sum()
    counts = counts.iloc[1:, :-1]
    values = counts.copy()
    values.index = counts.index.map(axis_label).str.wrap(20)
    values.columns = counts.columns.map(axis_label).str.wrap(18)
    with plot_lock():
        fig = draw_matrix(values, counts.map("{:.0f}".format), pairs=True)
        show_chart(fig, title, counts.astype("Int64"))


def heatmap(title, membership, options, *, width=6.1):
    st.subheader(title, anchor=False)
    ids = membership.index.intersection(options.index)
    members = membership.loc[ids].astype(int)
    counts = members.T.dot(options.loc[ids].astype(int))
    sizes = members.sum()
    if not sizes.any():
        st.info("No eligible answers")
        return
    st.caption("Across all selected respondents who answered both questions, regardless of Compare by.")
    small_groups(sizes)
    sizes = sizes[sizes > 0]
    counts = counts.loc[sizes.index]
    values = counts.div(sizes, axis=0).astype(float)
    labels = percentage_labels(counts, values)
    names = counts.index.map(axis_label).str.wrap(24)
    values.index = names + [f"\n(n={size})" for size in sizes]
    values.columns = counts.columns.map(axis_label).str.wrap(13)
    with plot_lock():
        fig = draw_matrix(values, labels.to_numpy(), width=width)
        table = counts.rename(index=lambda name: f"{name} (n={sizes[name]})")
        show_chart(fig, title, table)


# Streamlit controls and topic tabs
EXPERIENCE = "Work experience"
OVERALL = "Overall"
USE_GROUPS = [RECENT_USERS, NONUSERS]
TOPICS = ["Demographics", "AI use", "Barriers & facilitators", "Access"]
ADDITIONAL_FILTERS = [SPECIALTY, "Education", "Gender", "Sex", "Ethnicity"]
FILTERS = [ROLE, EXPERIENCE, *ADDITIONAL_FILTERS]
MULTIPLE = "Respondents could select several options, so percentages can total more than 100%."


def filter_options(people):
    options = {field: people[field].value_counts().index.tolist() for field in people}
    options[STATUS] = USE_GROUPS
    options[EXPERIENCE] = experience_order
    options["Education"] = education_order
    return options


def reset_filters():
    st.session_state[COUNTRY] = "All"
    st.session_state[STATUS] = "All"
    st.session_state["comparison"] = OVERALL
    st.session_state["exclude"] = False
    for field in FILTERS:
        st.session_state[field] = []


def compare_by():
    return st.selectbox(
        "Compare by", [OVERALL, COUNTRY, *FILTERS, STATUS], key="comparison",
        help="Groups frequency charts across all tabs. Relationship charts use the full eligible selection.",
    )


def shared_filters(people, options):
    with st.sidebar:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Filters", anchor=False)
            st.button("Reset", on_click=reset_filters, help="Reset shared filters")
        selected_count = st.empty()
        country = st.segmented_control(
            "Country",
            ["All", "United Kingdom", "United States"],
            format_func=axis_label,
            default="All",
            required=True,
            key=COUNTRY,
            width="stretch",
        )
        status = st.selectbox(
            STATUS, ["All", *USE_GROUPS], key=STATUS,
            help="Based on work tasks in the past 30 days. All includes people who skipped this question.",
        )
        for field in [ROLE, EXPERIENCE]:
            st.multiselect(field, options[field], key=field, placeholder="All")
        with st.expander("Additional filters"):
            for field in ADDITIONAL_FILTERS:
                st.multiselect(field, options[field], key=field, placeholder="All")

    selected = people
    labels = []
    for field, value in [(COUNTRY, country), (STATUS, status)]:
        if value != "All":
            selected = selected[selected[field] == value]
            labels.append(value)
    for field in FILTERS:
        values = st.session_state[field]
        if values and len(values) < len(options[field]):
            selected = selected[selected[field].isin(values)]
            labels.append(", ".join(values))
    count = f"{len(selected)} respondent" + ("s" if len(selected) != 1 else "")
    selected_count.write(f"**{count}** selected")
    return selected, " · ".join(labels)


def survey_notes():
    with st.expander("Definitions"):
        st.markdown("""
**Selected respondents** meet all active filters. **Task respondents** answered the question about AI use at work in the past 30 days.

**Use status** comes from that task question. A **recent user** selected at least one work task, even if they also reported nonuse. A **nonuser** selected only nonuse. People who skipped the question have no assigned status and are excluded from status comparisons.

**Multiple task categories** measures the share of recent users who selected two or more work tasks.

A **barrier** is the main factor limiting AI use at work in the past 30 days. A **facilitator** would encourage more AI use at work.

An **access route** describes how someone accesses AI for work. A **personal tool or account** is one their employer did not provide. The access question gave no time frame.

**Reading the results**

Within each group, percentages use the people who answered that question. Each person counts once in the denominator. Multiple selections can make percentages total more than 100%.

Interpret groups of fewer than 10 people with care. Participation was voluntary and answers were self-reported.
""")
    with st.expander("Sources"):
        st.markdown(
            "**Dataset**  \n"
            "[USA and UK Healthcare Provider Survey on AI Use]"
            "(https://www.kaggle.com/datasets/IFRL-AWRI/usa-and-uk-healthcare-provider-survey-on-ai-use/versions/2)"
            " · Kaggle, version 2"
        )
        st.markdown(
            "**Original study**  \n"
            "[Sezgin et al. (2026), *JMIR Formative Research*, e100681](https://doi.org/10.2196/100681)"
        )
        st.caption(
            "This dashboard is an independent analysis of publicly available survey data "
            "and is not affiliated with or endorsed by the original study authors."
        )


def percentage_metric(column, label, count, size, help_text):
    column.metric(label, f"{count / size:.1%}" if size else "—", help=help_text)
    caption = f"{count} of {size}" if size else "No eligible answers"
    if 0 < size < 10:
        caption += " · Small group"
    column.caption(caption)


def summary(tables, users, selected_count):
    selected, recent, multiple, personal = st.columns(4)
    selected.metric("Selected respondents", selected_count, help="Everyone who meets the current filters.")
    access = tables[ACCESS]["Personal tool or account"]
    percentage_metric(
        recent, "Recent AI users", len(users), len(tables[TASKS]),
        "Task respondents who used AI at work in the past 30 days.",
    )
    percentage_metric(
        multiple, "Multiple task categories", users.sum(axis=1).ge(2).sum(), len(users),
        "Recent users who selected two or more tasks.",
    )
    percentage_metric(
        personal, "Personal tools or accounts", access.sum(), len(access),
        "People who reported personal tools among those who answered the access question.",
    )


def comparison_groups(selected, comparison, options):
    if comparison == OVERALL:
        return {OVERALL: selected.index}
    groups = selected.groupby(comparison).groups
    return {name: groups[name] for name in options[comparison] if name in groups}


def chart_pair(groups, answers):
    # A group can have respondents but no answers to this question.
    eligible = sum(answers.index.isin(ids).any() for ids in groups.values())
    if eligible <= MAX_PAIRED_GROUPS:
        return st.columns(2)
    return st.container(), st.container()


def demographics_tab(selected, options, groups):
    questions = [
        (ROLE, "Which professions were represented?"),
        (COUNTRY, "Where did respondents live?"),
        (EXPERIENCE, "How much work experience did respondents report?"),
        (SPECIALTY, "Which clinical specialties were represented?"),
    ]
    columns = st.columns(2) if len(groups) <= MAX_PAIRED_GROUPS else [st.container()]
    for i, (field, title) in enumerate(questions):
        with columns[i % len(columns)]:
            flags = pd.get_dummies(selected[field]).reindex(columns=options[field], fill_value=False)
            frequencies(title, flags, groups)


def task_tab(tasks, users, groups):
    group_rates = []
    for name, ids in groups.items():
        eligible = len(tasks.index.intersection(ids))
        if eligible:
            group_rates.append(
                f"{axis_label(name)} {rate(len(users.index.intersection(ids)), eligible)}"
            )
    if len(group_rates) > 1:
        st.caption("Recent AI use · " + " · ".join(group_rates))
    left, right = chart_pair(groups, tasks)
    with left:
        frequencies(
            "Which tasks did respondents use AI for in the past 30 days?",
            tasks,
            groups,
            help_text=MULTIPLE
            + " Reported nonuse is a survey choice. One respondent also selected work tasks and counts as a recent user.",
        )
    with right:
        task_pairs(users)


def barriers_tab(barriers, facilitators, groups):
    exclude = st.toggle(
        "Exclude facilitator answers with more than two choices", key="exclude", persist_state="session"
    )
    included = facilitators[facilitators.sum(axis=1) <= 2] if exclude else facilitators
    details = []
    for name, ids in groups.items():
        total = len(facilitators.index.intersection(ids))
        kept = len(included.index.intersection(ids))
        details.append(f"{name} · {kept} included · {total - kept} excluded")
    st.caption(
        f"{len(included)} included · {len(facilitators) - len(included)} excluded",
        help="\n\n".join(details),
    )
    left, right = chart_pair(groups, barriers)
    with left:
        frequencies("What was the main barrier to AI use at work?", barriers, groups)
    with right:
        frequencies(
            "What would encourage respondents to use AI more?",
            included,
            groups,
            help_text=MULTIPLE,
        )
    heatmap("What might encourage people who share a barrier?", barriers, included, width=12)


def access_tab(access, tasks, groups):
    st.caption(
        "Tasks refer to the past 30 days. The access question gave no time frame. The survey cannot link a particular tool to a task."
    )
    left, right = chart_pair(groups, access)
    with left:
        frequencies(
            "Where do respondents access AI tools for work?",
            access,
            groups,
            help_text=MULTIPLE,
        )
    with right:
        heatmap(
            "Which access routes did respondents report for each task group?",
            tasks,
            access.drop(columns=NONUSE),
        )


def main():
    title = "AI Use Among Healthcare Professionals"
    st.set_page_config(page_title=title, layout="wide")
    st.html("""<style>
        .stMainBlockContainer {padding-inline: 1.6rem; padding-bottom: 1rem;}
        .stMain [data-testid="stVerticalBlock"] {gap: .45rem;}
        .stMain h3 {font-size: 1.04rem; line-height:1.3; padding: .25rem 0; margin-bottom:.4rem;}
        .stMain h1 {font-size:1.5rem; padding:0 0 .75rem;}
    </style>""")
    try:
        people, tables = load_survey()
    except OSError:
        st.error("Could not load the survey CSV. Check that Kaggle is available and try again.")
        return
    except (ValueError, KeyError):
        st.error("The downloaded data did not match the expected Kaggle version 2 survey.")
        return
    options = filter_options(people)
    selected, filter_summary = shared_filters(people, options)
    with st.sidebar:
        comparison = compare_by()
        survey_notes()
    st.title(title, anchor=False)
    if filter_summary:
        st.caption(filter_summary)
    if selected.empty:
        st.info("No respondents match these filters. Change a selection or choose Reset in the sidebar.")
    for question, table in tables.items():
        filtered = table.loc[table.index.intersection(selected.index)]
        if question in [TASKS, FACILITATORS]:
            filtered = filtered[filtered.sum().sort_values(ascending=False).index]
        tables[question] = filtered
    tasks = tables[TASKS]
    work_tasks = tasks.drop(columns=NONUSE)
    users = work_tasks.loc[selected.index[selected[STATUS] == RECENT_USERS]]
    if not selected.empty:
        summary(tables, users, len(selected))
    tabs = st.tabs(TOPICS, default="AI use", key="topic", on_change="rerun")
    if selected.empty:
        return
    groups = comparison_groups(selected, comparison, options)
    if not groups:
        st.info("No selected respondents have a use status. Choose another comparison.")
        return
    for topic, tab in zip(TOPICS, tabs):
        if not tab.open:
            continue
        with tab:
            if topic == "Demographics":
                demographics_tab(selected, options, groups)
            elif topic == "AI use":
                task_tab(tasks, users, groups)
            elif topic == "Access":
                access_tab(tables[ACCESS], work_tasks, groups)
            else:
                barriers_tab(tables[BARRIER], tables[FACILITATORS], groups)


if __name__ == "__main__":
    main()
