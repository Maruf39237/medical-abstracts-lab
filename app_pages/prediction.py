from utils.ui import *
from utils.inference import predict_many
import random
import hashlib
import altair as alt
from html import escape


c = data()
rows = [r for r in c['models'] if available(r)]


@st.cache_resource
def load_test_data():
    from datasets import load_dataset

    test_data = load_dataset(
        'TimSchopf/medical_abstracts',
        'default',
        split='test'
    )

    label_data = load_dataset(
        'TimSchopf/medical_abstracts',
        'labels',
        split='train'
    )

    label_map = {
        row['condition_label']: row['condition_name'].lower().strip()
        for row in label_data
    }

    return test_data, label_map


def reset_results():
    for k in ['prediction_result', 'revealed_signature']:
        st.session_state.pop(k, None)


def clear_abstract():
    st.session_state.abstract_input = ''

    for k in ['sample_hash', 'sample_label', 'load_error']:
        st.session_state.pop(k, None)

    reset_results()


def input_changed():
    for k in ['sample_hash', 'sample_label', 'load_error']:
        st.session_state.pop(k, None)

    reset_results()


def load_random():
    try:
        test_data, label_map = load_test_data()
        example = random.choice(test_data)

        text = example['medical_abstract']
        label = label_map[example['condition_label']]

        st.session_state.abstract_input = text
        st.session_state.sample_label = label

        st.session_state.sample_hash = hashlib.sha256(
            text.encode()
        ).hexdigest()

        st.session_state.pop('load_error', None)

        reset_results()

    except Exception as error:
        st.session_state.load_error = str(error)


st.title('Predict a medical abstract 🎯')
st.markdown('#### Classify an abstract with one or more models and compare their scores.')


with st.expander('Which model should I choose? 🧭'):

    st.markdown("""
    ### Model Selection Guide

    Choose a model based on classification performance,
    inference speed, memory requirements and abstract length.

    The following recommendations are based on the completed
    experiments and local inference measurements.
    """)

    bench = ROOT / 'Results/Reports/inference_smoke_test.csv'
    memory_ranges = {}
    if bench.is_file():
        try:
            measured = pd.read_csv(bench)
            measured = measured[measured['ok'].astype(str).str.lower() == 'true'].copy()
            measured['Architecture'] = measured['id'].map(lambda value: str(value).partition('::')[0])
            measured['worker_peak_rss_mb'] = pd.to_numeric(measured['worker_peak_rss_mb'], errors='coerce')
            for architecture, group in measured.groupby('Architecture'):
                values = group['worker_peak_rss_mb'].dropna()
                if not values.empty:
                    memory_ranges[architecture] = f'{values.min():.0f}–{values.max():.0f} MiB'
        except (OSError, ValueError, KeyError):
            st.caption('Local resource measurements are unavailable.')

    st.markdown('### Best Variant from Each Architecture')

    records = []

    for arch in ARCHITECTURES:

        variants = ranked(
            [r for r in rows if r['architecture'] == arch],
            'validation_macro_f1'
        )

        if variants:

            best = variants[0]

            records.append({
                'Architecture': arch,
                'Best Configuration': model_method_name(best['method']),
                'Validation Macro-F1': pct(best['metrics'].get('validation_macro_f1')),
                'Test Accuracy': pct(best['metrics'].get('accuracy')),
                'Test Macro-F1': pct(best['metrics'].get('macro_f1')),
                'Observed worker RAM': memory_ranges.get(arch, '—')
            })

    st.dataframe(
        pd.DataFrame(records),
        hide_index=True,
        width='stretch'
    )

    st.caption(
        'The best available variant of each architecture is selected '
        'using validation Macro-F1, not test performance.'
    )

    best_overall = ranked(rows, 'validation_macro_f1')

    if best_overall:

        st.markdown('### Recommended Overall Model')

        st.success(model_display_name(best_overall[0]))

        stat_cards(best_overall[0])

    st.markdown("""
    **Quick selection tips**

    - Recommended: top six variants by validation Macro-F1.
    - All variants: browse every available configuration.
    - Test-based rankings: historical reference only.
    - Resource tiers: catalog estimates, not measured RAM.
    - Extended Context (512): retains more input tokens.
    """)
    st.caption('Memory ranges are from local single-abstract checks, not full benchmarks. See Resource Usage for timings and Training Experiments for configuration details.')


if not rows:
    st.error('No model variants are currently available. See Resource Usage for details.')
    st.stop()


st.caption(f'{len(rows)}/{len(c["models"])} model variants available.')

mode_col, category_col = st.columns([1, 1])

with mode_col:
    mode = st.radio(
        'Mode',
        ['Single model', 'Compare models sequentially'],
        horizontal=True
    )


filters = [
    'Recommended (validation F1)',
    'Highest test accuracy (reference)',
    'Highest macro recall (reference)',
    'Class specialist (reference)',
    'All variants',
    'Ultra lightweight',
    'Lightweight',
    'Medium',
    'Heavy'
]


with category_col:
    category = st.selectbox('Model category', filters)


if category == 'Recommended (validation F1)':
    pool = ranked(rows, 'validation_macro_f1')[:6] or rows

elif category == 'Highest test accuracy (reference)':
    pool = ranked(rows, 'accuracy')[:6]

elif category == 'Highest macro recall (reference)':
    pool = ranked(rows, 'macro_recall')[:6]

elif category == 'Class specialist (reference)':
    target = st.selectbox('Reference category', c['labels'], format_func=str.title)

    criterion = st.radio(
        'Class metric',
        ['recall', 'f1', 'precision'],
        horizontal=True
    )

    def score(r):
        return next(
            (
                x[criterion]
                for x in r['classes']
                if x['class'] == target
            ),
            None
        )

    pool = sorted(
        [r for r in rows if score(r) is not None],
        key=score,
        reverse=True
    )[:6]

elif category == 'All variants':
    pool = rows

else:
    pool = [r for r in rows if r['tier'] == category]


if '(reference)' in category:
    st.caption(
        'Historical test-set ranking, for comparison only. '
        'Validation F1 remains the official recommendation criterion.'
    )


if not pool:
    st.info('No available variants in this category.')
    st.stop()


if mode == 'Single model':

    arch_col, model_col = st.columns(2)

    with arch_col:
        a = st.selectbox(
            'Architecture',
            list(dict.fromkeys(r['architecture'] for r in pool))
        )

    with model_col:
        chosen = [
            choose_variant(
                [r for r in pool if r['architecture'] == a],
                'predmodel'
            )
        ]

else:

    byid = {r['id']: r for r in pool}

    if category == 'All variants':

        selection_key = 'pred_all_variants'
        all_option = '__select_all__'

        def select_all_variants():
            selected = st.session_state[selection_key]

            if all_option in selected:
                st.session_state[selection_key] = list(byid)

        ids = st.multiselect(
            'Variants to compare',
            options=[all_option] + list(byid),
            format_func=lambda x: (
                f'Select all {len(byid)} variants'
                if x == all_option
                else model_display_name(x)
            ),
            key=selection_key,
            on_change=select_all_variants
        )

    else:

        ids = st.multiselect(
            'Variants to compare',
            list(byid),
            default=list(byid)[:min(2, len(byid))],
            format_func=model_display_name
        )

    chosen = [byid[x] for x in ids if x in byid]

    if len(chosen) > 6:
        st.warning(
            'Models run sequentially. Selecting many variants '
            'may increase total prediction time.'
        )

    # byid = {r['id']: r for r in pool}

    # ids = st.multiselect(
    #     'Variants to compare',
    #     list(byid),
    #     default=list(byid)[:min(2, len(byid))],
    #     format_func=model_display_name
    # )

    # chosen = [byid[x] for x in ids]
    # if len(chosen) > 6:
    #     st.warning('Models run sequentially. Selecting many variants may increase total prediction time.')


if chosen:

    st.caption(f'{len(chosen)} model variant(s) selected.' if len(chosen) > 1 else f'Selected: {model_display_name(chosen[0])}')

    with st.expander('Model specifications and saved evaluation'):

        stat_cards(chosen[0])
        st.caption(chosen[0]['evaluation_precision'])

        show_table(chosen)

        st.dataframe(
            [
                {
                    'Variant': model_display_name(r),
                    'Max tokens': r['max_length'],
                    'Artifact': r['model_type'],
                    'Disk MiB': r['size_mb'],
                    'Tier': r['tier']
                }
                for r in chosen
            ],
            hide_index=True,
            width='stretch'
        )


if 'abstract_input' not in st.session_state:
    st.session_state.abstract_input = ''


actions = st.columns([1, 1, 1])


with actions[0]:
    st.button(
        'Clear abstract and results',
        on_click=clear_abstract
    )


with actions[2]:
    st.button(
        'Load Random Abstract',
        icon=':material/shuffle:',
        on_click=load_random
    )


if st.session_state.get('load_error'):
    st.error(
        f"Unable to load test sample: "
        f"{st.session_state.load_error}"
    )


text = st.text_area(
    'Medical abstract',
    key='abstract_input',
    height=240,
    max_chars=16000,
    placeholder='Paste a de-identified medical research abstract…',
    on_change=input_changed
)


st.caption(
    'Do not enter personal health records or identifying information. '
    'Long abstracts may be truncated according to the selected training configuration.'
)


signature = hashlib.sha256(
    (text + '\0' + '\0'.join(r['id'] for r in chosen)).encode()
).hexdigest()


p1, p2, p3 = st.columns([1, 1, 1])
with p2:
    predict_clicked = st.button(
        'Predict',
        type='primary',
        width='stretch',
        disabled=not text.strip() or not chosen
    )

if predict_clicked:
    reset_results()
    bar = st.progress(0, text='Preparing inference')
    try:

        results = predict_many(
            chosen,
            text,
            lambda i, n, name: bar.progress(
                i / n,
                text=f'Running model {i + 1} of {n} · {model_display_name(name)}'
            )
        )

        bar.progress(1, text='Inference workers closed')

        st.session_state.prediction_result = {
            'signature': signature,
            'rows': results
        }

    except Exception as error:
        st.error('Prediction could not be completed. Try again or select fewer models.')
        with st.expander('Technical details'):
            st.text(str(error))

    finally:
        bar.empty()


res = st.session_state.get('prediction_result')


if res and res['signature'] == signature:

    good = [r for r in res['rows'] if r.get('ok')]

    for r in res['rows']:
        if not r.get('ok'):
            st.error(f"{model_display_name(r)}: {model_display_text(r['error'])}")

    if good:

        st.divider()
        st.subheader('Prediction results')

        class_names = list(c['labels'])
        class_colors = ['#818CF8', '#22D3EE', '#34D399', '#A78BFA', '#FBBF24']

        st.caption(f'{len(good)} of {len(res["rows"])} selected models completed prediction.')

        for i, r in enumerate(good, start=1):
            with st.container(border=True):
                st.markdown(f"**{i:02d}. {model_display_name(r)}**")
                st.caption('Predicted category')
                st.markdown(f"#### {r['label'].title()}")

                prob = pd.DataFrame({
                    'Condition': [label.title() for label in class_names],
                    'Probability': [r['probabilities'][label] for label in class_names],
                    'Class order': list(range(len(class_names)))
                })

                score_text = pct(r['probabilities'][r['label']])
                chart_col, detail_col = st.columns([1, 2], vertical_alignment='center')

                with chart_col:
                    pie = alt.Chart(prob).mark_arc(
                        innerRadius=58,
                        outerRadius=102,
                        stroke='#170F29',
                        strokeWidth=1.5
                    ).encode(
                        theta=alt.Theta('Probability:Q', stack='zero'),
                        color=alt.Color(
                            'Condition:N',
                            scale=alt.Scale(
                                domain=prob['Condition'].tolist(),
                                range=class_colors
                            ),
                            legend=None
                        ),
                        order=alt.Order('Class order:Q', sort='ascending'),
                        tooltip=[
                            alt.Tooltip('Condition:N', title='Category'),
                            alt.Tooltip('Probability:Q', title='Model score', format='.2%')
                        ]
                    )

                    center_data = pd.DataFrame({
                        'Score': [score_text],
                        'Label': ['Model score']
                    })
                    score = alt.Chart(center_data).mark_text(
                        fontSize=24, fontWeight='bold', dy=-8,
                        color='#F3EEFF'
                    ).encode(text='Score:N')
                    score_label = alt.Chart(center_data).mark_text(
                        fontSize=12, dy=15, color='#C1B1D9'
                    ).encode(text='Label:N')

                    chart = alt.layer(pie, score, score_label).properties(height=228)
                    st.altair_chart(chart, width='stretch')

                with detail_col:
                    st.markdown('**Class-wise scores**')
                    score_rows = []
                    for condition, value, color in zip(
                        prob['Condition'], prob['Probability'], class_colors
                    ):
                        percent = float(value) * 100
                        bar_width = min(100.0, max(0.0, percent))
                        score_rows.append(
                            '<div style="margin:0 0 12px;">'
                            '<div style="display:flex;align-items:baseline;'
                            'justify-content:space-between;gap:12px;margin-bottom:5px;">'
                            f'<span style="min-width:0;overflow-wrap:anywhere;">'
                            f'<span style="color:{color};">●</span> {escape(condition)}</span>'
                            f'<strong style="white-space:nowrap;font-variant-numeric:tabular-nums;">'
                            f'{percent:.2f}%</strong></div>'
                            '<div style="height:8px;background:#302047;border-radius:5px;overflow:hidden;">'
                            f'<div style="height:100%;width:{bar_width:.6f}%;background:{color};'
                            'border-radius:5px;"></div></div></div>'
                        )

                    st.markdown(
                        '<div style="font-size:0.9rem;line-height:1.4;">'
                        + ''.join(score_rows) + '</div>',
                        unsafe_allow_html=True
                    )

        st.caption('Model scores are uncalibrated softmax outputs, not clinical probabilities or a diagnosis.')

        with st.expander('Prediction details and resource usage'):
            st.dataframe(
                [
                    {
                        'Variant': model_display_name(x),
                        'Prediction': x['label'].title(),
                        'Score': max(x['probabilities'].values()),
                        'Truncated': x['truncated'],
                        'Tokens': x['token_count'],
                        'Load time (s)': x['load_seconds'],
                        'Inference (ms)': x['inference_ms'],
                        'Peak worker RAM (MiB)': x['worker_peak_rss_mb']
                    }
                    for x in good
                ],
                hide_index=True,
                width='stretch',
                column_config={'Score': st.column_config.NumberColumn(format='percent')}
            )

        if len(good) > 1:

            st.subheader('Class score comparison')

            st.dataframe(
                pd.DataFrame([
                    {
                        'Variant': model_display_name(x),
                        **{label.title(): value for label, value in x['probabilities'].items()}
                    }
                    for x in good
                ]),
                hide_index=True,
                width='stretch',
                column_config={label.title(): st.column_config.NumberColumn(format='percent') for label in class_names}
            )

        if (
            hashlib.sha256(text.encode()).hexdigest()
            == st.session_state.get('sample_hash')
            and 'sample_label' in st.session_state
        ):

            st.divider()

            r1, r2, r3 = st.columns([1, 1, 1])

            with r2:
                if st.button(
                    'Reveal Actual Category',
                    type='primary',
                    icon=':material/visibility:',
                    width='stretch',
                    key='reveal_answer'
                ):
                    st.session_state.revealed_signature = signature

            if st.session_state.get('revealed_signature') == signature:
                actual = st.session_state['sample_label']
                actual_key = actual.lower().strip()


                correct = sum(
                    x['label'].lower().strip() == actual_key
                    for x in good
                )

                c1, c2, c3, c4 = st.columns([2, 1, 1, 1])

                with c1:
                    with st.container(border=True, height=135):
                        st.markdown(
                            '<div style="text-align:center">Actual category</div>',
                            unsafe_allow_html=True
                        )
                        st.markdown(
                            f'<div style="text-align:center;font-size:1.25rem;font-weight:600">{escape(actual.title())}</div>',
                            unsafe_allow_html=True
                        )

                for col, label, value in zip(
                    [c2, c3, c4],
                    ['Compared', 'Correct', 'Incorrect'],
                    [len(good), correct, len(good) - correct]
                ):
                    with col:
                        with st.container(border=True, height=135):
                            st.metric(label, value)
                            
                st.caption('Counts include successful predictions only.')
                st.subheader('Prediction Comparison')

                for i, x in enumerate(good, start=1):
                    with st.container(border=True):
                        model_col, result_col = st.columns(
                            [1, 1], vertical_alignment='center'
                        )

                        with model_col:
                            st.markdown(f"**{i:02d}. {model_display_name(x)}**")

                        with result_col:
                            if x['label'].lower().strip() == actual_key:
                                st.success(x['label'].title())
                                st.caption('Correct prediction')
                            else:
                                st.error(x['label'].title())
                                st.caption('Incorrect prediction')
