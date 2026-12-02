from utils.ui import *
from utils.supplemental_ui import class_details
import altair as alt
from html import escape

c = data()
st.subheader('Class-wise Analysis')
left, right = st.columns(2)
metric_names = {'recall': 'Recall', 'f1': 'F1-score', 'precision': 'Precision', 'correct': 'Correct predictions'}
with left:
    label = st.selectbox('Medical category', c['labels'], format_func=str.title)
with right:
    metric = st.radio('Rank by', list(metric_names), format_func=metric_names.get, horizontal=True)
records = []
for row in c['models']:
    cl = next((x for x in row['classes'] if x['class'] == label), None)
    if cl:
        records.append({'Variant': model_display_name(row), **cl})

if records:
    frame = pd.DataFrame(records).sort_values(metric, ascending=False, na_position='last')
    valid = frame.dropna(subset=[metric])
    if not valid.empty:
        best = valid.iloc[0]
        a, b, d = st.columns(3)
        a.metric('Top ' + metric_names[metric], str(int(best[metric])) if metric == 'correct' else pct(best[metric]), border=True)
        b.metric('Correct / actual', f"{best['correct']} / {best['support']}", border=True)
        d.metric('Missed', int(best['missed']), border=True)
        with st.container(border=True):
            st.markdown(f'<div style="text-align:center">Highest recorded variant<br><strong>{escape(best["Variant"])}</strong></div>', unsafe_allow_html=True)
        n = st.slider('Variants in chart', 1, len(valid), min(10, len(valid)), key='class_chart_n') if len(valid) > 1 else 1
        plot = valid.head(n)
        fmt = ',.0f' if metric == 'correct' else '.2%'
        limit = max(float(plot[metric].max()) * 1.15, 1) if metric == 'correct' else 1.10
        bars = alt.Chart(plot).encode(x=alt.X(f'{metric}:Q', title=metric_names[metric], scale=alt.Scale(domain=[0, limit]), axis=alt.Axis(format=',.0f' if metric == 'correct' else '.0%')), y=alt.Y('Variant:N', sort=plot['Variant'].tolist(), title=None, axis=alt.Axis(labelLimit=500)), tooltip=[alt.Tooltip('Variant:N'), alt.Tooltip(f'{metric}:Q', format=fmt)])
        st.altair_chart((bars.mark_bar(color='#B794F6', cornerRadiusEnd=4) + bars.mark_text(align='left', dx=5, color='#F3EEFF').encode(text=alt.Text(f'{metric}:Q', format=fmt))).properties(height=max(150, len(plot) * 36)), width='stretch')
    else:
        st.info('No saved values for this metric.')
    if frame['support'].nunique() > 1:
        st.warning('Class support differs across variants; counts alone are not comparable.')
    table = frame.drop(columns='class').rename(columns={'correct': 'Correct', 'support': 'Actual', 'missed': 'Missed', 'false_positive': 'False positives', 'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1-score'})
    st.dataframe(table, hide_index=True, width='stretch', column_config={k: st.column_config.NumberColumn(format='percent') for k in ['Precision', 'Recall', 'F1-score']})
    st.download_button('Download class results', table.to_csv(index=False).encode('utf-8'), file_name='class_results.csv', mime='text/csv')
else:
    st.info('No saved class-wise metrics for this category.')

st.divider()
st.subheader('Confusion matrix')
r = choose_variant(c['models'], 'classmatrix')
if r.get('confusion_matrix'):
    labels = [x.title() for x in c['labels']]
    mat = pd.DataFrame(r['confusion_matrix'], index=labels, columns=labels)
    mode = st.radio('Display', ['Raw counts', 'Normalized (%)'], horizontal=True)
    normalized = mode == 'Normalized (%)'
    values = mat.div(mat.sum(axis=1).replace(0, float('nan')), axis=0) if normalized else mat
    long = values.rename_axis('Actual').reset_index().melt(id_vars='Actual', var_name='Predicted', value_name='Value').dropna(subset=['Value'])
    fmt = '.1%' if normalized else ',.0f'
    axes = alt.Chart(long).encode(x=alt.X('Predicted:N', sort=labels, axis=alt.Axis(labelAngle=-35, labelLimit=190)), y=alt.Y('Actual:N', sort=labels, axis=alt.Axis(labelLimit=220)), tooltip=[alt.Tooltip('Actual:N'), alt.Tooltip('Predicted:N'), alt.Tooltip('Value:Q', format=fmt)])
    max_value = 1 if normalized else max(1, float(mat.max().max()))
    heat = axes.mark_rect(stroke='#170F29').encode(color=alt.Color('Value:Q', scale=alt.Scale(scheme='purples', domain=[0, max_value]), legend=alt.Legend(format=fmt)))
    text = axes.mark_text(fontSize=13).encode(text=alt.Text('Value:Q', format=fmt), color=alt.condition(f'datum.Value > {max_value * .55}', alt.value('white'), alt.value('#170F29')))
    st.altair_chart((heat + text).properties(height=330), width='stretch')
    st.caption('Rows represent actual categories; columns represent predicted categories. Normalization is by actual category (row); rows without samples are undefined.')
    with st.expander('View matrix and class metrics'):
        st.dataframe(values.style.format('{:.1%}', na_rep='—') if normalized else values, width='stretch')
        details = pd.DataFrame(r['classes']).rename(columns={'class': 'Category', 'correct': 'Correct', 'support': 'Actual', 'missed': 'Missed', 'false_positive': 'False positives', 'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1-score'})
        if not details.empty:
            details['Category'] = details['Category'].str.title()
            st.dataframe(details, hide_index=True, width='stretch', column_config={k: st.column_config.NumberColumn(format='percent') for k in ['Precision', 'Recall', 'F1-score']})
else:
    st.info('No saved confusion matrix for this variant.')
st.caption('Historical test-set results are not guarantees of future performance.')


class_details(r)
