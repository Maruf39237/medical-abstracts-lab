from utils.ui import *
import streamlit as st

st.title('Medical Abstracts Lab 🩺')
st.markdown('##### Classify medical abstracts and compare language model performance and computational efficiency.')

st.divider()

c = data()
rows = c['models']
ready = [r for r in rows if available(r)]

for col, name, value in zip(
    st.columns(4),
    ['Architectures', 'Model variants', 'Available variants', 'Medical categories'],
    [
        len({r['architecture'] for r in rows}),
        len(rows),
        len(ready),
        len(c['labels'])
    ]
):
    with col:
        with st.container(border=True):
            st.metric(name, value)


st.subheader('Explore the experiment')

destinations = [
    (
        'Predict an abstract',
        'Try a single model or compare several predictions.',
        'prediction',
        ':material/psychology:'
    ),
    (
        'Explore the dataset',
        'View class distributions, text features and saved visualizations.',
        'eda',
        ':material/analytics:'
    ),
    (
        'Training experiments',
        'Compare improvement methods against the baselines.',
        'experiments',
        ':material/science:'
    ),
    (
        'Compare models',
        'Inspect rankings, class-wise scores and confusion matrices.',
        'results',
        ':material/leaderboard:'
    ),
    (
        'Resource usage',
        'Inspect model availability, memory and inference timing.',
        'resources',
        ':material/memory:'
    ),
    (
        'About this project',
        'Explore the methodology, evaluation process and limitations.',
        'about',
        ':material/info:'
    )
]

for group in (destinations[:3], destinations[3:]):
    for col, (title, desc, page, icon) in zip(st.columns(3), group):
        with col:
            with st.container(border=True):
                st.markdown(f'**{title}**')
                st.write(desc)
                st.page_link(
                    f'app_pages/{page}.py',
                    label='Open',
                    icon=icon
                )


st.subheader('Recommended model')

best = ranked(ready, 'validation_macro_f1')

if best:

    r = best[0]

    with st.container(border=True):

        st.markdown(f"**{model_display_name(r)}**")

        stat_cards(r)

        st.caption(
            'Selected using validation Macro-F1. '
            'Test scores are reported for comparison.'
        )

else:
    st.info('Validation scores are not available for recommendation.')


st.subheader('Five classification targets')

c1, c2, c3 = st.columns(3)

with c1:
    with st.container(border=True):
        st.markdown('###### 1. Neoplasms')

with c2:
    with st.container(border=True):
        st.markdown('###### 2. Digestive System Diseases')

with c3:
    with st.container(border=True):
        st.markdown('###### 3. Nervous System Diseases')

with c1:
    with st.container(border=True):
        st.markdown('###### 4. Cardiovascular Diseases')

with c2:
    with st.container(border=True):
        st.markdown('###### 5. General Pathological Conditions')