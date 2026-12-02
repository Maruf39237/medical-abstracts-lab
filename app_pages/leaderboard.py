from utils.ui import *
from utils.supplemental_ui import advanced_section, lora_comparison
import altair as alt
from html import escape

c = data()
rows = c['models']
st.subheader('Model Leaderboard')

for col, metric in zip(st.columns(3), ['validation_macro_f1', 'accuracy', 'macro_f1']):
    top = ranked(rows, metric)
    with col:
        with st.container(border=True):
            st.markdown(f'<div style="text-align:center;color:#C1B1D9;font-weight:600">{escape(SCORES[metric])}</div>', unsafe_allow_html=True)
            st.metric('Highest recorded', pct(top[0]['metrics'][metric]) if top else '—')
            if top:
                name = escape(model_display_name(top[0])).replace(' — ', ' — <br>', 1)
                st.markdown(f'<div style="text-align:center;padding-bottom:12px">{name}</div>', unsafe_allow_html=True)

cols = st.columns(4)
with cols[0]:
    metric = st.selectbox('Rank by', list(SCORES), format_func=SCORES.get)
with cols[1]:
    method = st.selectbox('Training method', ['All', *METHODS], format_func=model_method_name)
with cols[2]:
    tier = st.selectbox('Resource tier', ['All', *dict.fromkeys(TIERS.values())])
with cols[3]:
    arch = st.selectbox('Architecture', ['All', *ARCHITECTURES])
filtered = [r for r in rows if (method == 'All' or r['method'] == method) and (tier == 'All' or r['tier'] == tier) and (arch == 'All' or r['architecture'] == arch)]
ordered = ranked(filtered, metric)
missing = [r for r in filtered if r not in ordered]
if ordered:
    if metric == 'correct_cases' and len({r['metrics'].get('test_cases') for r in ordered}) > 1:
        st.warning('Test set sizes differ. Correct counts are not directly comparable.')
    n = st.slider('Show top variants', 1, len(ordered), min(10, len(ordered))) if len(ordered) > 1 else 1
    shown = ordered[:n]
    fmt = ',.0f' if metric == 'correct_cases' else '.2%'
    axis_fmt = ',.0f' if metric == 'correct_cases' else '.0%'
    f = pd.DataFrame({'Variant': [model_display_name(r) for r in shown], 'Score': [r['metrics'][metric] for r in shown]})
    limit = max(float(f['Score'].max()) * 1.15, 1) if metric == 'correct_cases' else 1.10
    bars = alt.Chart(f).encode(x=alt.X('Score:Q', title=SCORES[metric], axis=alt.Axis(format=axis_fmt), scale=alt.Scale(domain=[0, limit])), y=alt.Y('Variant:N', sort=f['Variant'].tolist(), title=None, axis=alt.Axis(labelLimit=500, labelFontSize=12, labelPadding=10)), tooltip=[alt.Tooltip('Variant:N'), alt.Tooltip('Score:Q', title=SCORES[metric], format=fmt)])
    chart = bars.mark_bar(color='#B794F6', cornerRadiusEnd=4) + bars.mark_text(align='left', dx=5, color='#F3EEFF').encode(text=alt.Text('Score:Q', format=fmt))
    st.altair_chart(chart.properties(height=max(150, len(f) * 38)), width='stretch')
    table = metric_table(shown)
    table.insert(0, 'Rank', range(1, len(table) + 1))
    st.dataframe(table, hide_index=True, width='stretch', column_config={k: st.column_config.NumberColumn(format='percent') for k in ['Validation F1', 'Accuracy', 'Macro-F1', 'Macro recall', 'Macro precision', 'ROC-AUC']})
    st.download_button('Download displayed rankings', table.to_csv(index=False).encode('utf-8'), file_name='model_rankings.csv', mime='text/csv')
    if len(ordered) > n or missing:
        with st.expander('All matching variants'):
            all_table = metric_table(ordered + missing)
            all_table.insert(0, 'Rank', list(range(1, len(ordered) + 1)) + [None] * len(missing))
            st.dataframe(all_table, hide_index=True, width='stretch', column_config={k: st.column_config.NumberColumn(format='percent') for k in ['Validation F1', 'Accuracy', 'Macro-F1', 'Macro recall', 'Macro precision', 'ROC-AUC']})
else:
    st.info('No saved scores match these filters.')
st.caption(f'{len(ordered)} scored variants · {len(missing)} without this score. Recommendations use validation Macro-F1; test rankings are descriptive.')


advanced_section(filtered)
lora_comparison()
