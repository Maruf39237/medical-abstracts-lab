from utils.ui import *
from utils.supplemental_ui import training_data_section, history_section, experiment_exports
import altair as alt

c = data()
rows = c['models']
st.title('Training Experiments 🧪')
st.markdown('#### Compare training configurations against the baseline of each architecture.')

left, right = st.columns(2)
with left:
    metric = st.selectbox('Metric', ['accuracy', 'macro_f1', 'validation_macro_f1', 'macro_recall', 'macro_roc_auc_ovr'], format_func=SCORES.get)
with right:
    arch = st.selectbox('Architecture', ARCHITECTURES)
selected = [r for r in rows if r['architecture'] == arch]
base = next((num(r['metrics'].get(metric)) for r in selected if r['method'] == 'baseline'), None)
ordered = ranked(selected, metric)
if ordered:
    best = ordered[0]
    score = best['metrics'][metric]
    gain = 100 * (score - base) if base is not None else None
    a, b, d = st.columns(3)
    a.metric('Baseline score', pct(base), border=True)
    b.metric('Best score', pct(score), border=True)
    d.metric('Best gain vs baseline', f'{gain:+.2f} pp' if gain is not None else '—', border=True)
    st.markdown(f"**Best configuration:** {model_method_name(best['method'])}")
    f = pd.DataFrame([{'Method': model_method_name(r['method']), 'Score': r['metrics'][metric], 'Gain (pp)': 100 * (r['metrics'][metric] - base) if base is not None else None, 'Baseline': r['method'] == 'baseline'} for r in ordered])
    bars = alt.Chart(f).encode(y=alt.Y('Method:N', sort=f['Method'].tolist(), title=None, axis=alt.Axis(labelLimit=400)), x=alt.X('Score:Q', title=SCORES[metric], axis=alt.Axis(format='.0%'), scale=alt.Scale(domain=[0, 1.10])), tooltip=[alt.Tooltip('Method:N'), alt.Tooltip('Score:Q', format='.2%'), alt.Tooltip('Gain (pp):Q', format='+.2f')])
    chart = bars.mark_bar(cornerRadiusEnd=4).encode(color=alt.condition('datum.Baseline', alt.value('#94A3B8'), alt.value('#B794F6'))) + bars.mark_text(align='left', dx=5, color='#F3EEFF').encode(text=alt.Text('Score:Q', format='.2%'))
    st.altair_chart(chart.properties(height=max(240, len(f) * 40)), width='stretch')
    table = f.drop(columns='Baseline').copy()
    table['Score'] = table['Score'].map(pct)
    def gain_color(value):
        if pd.isna(value) or value == 0:
            return ''
        return 'color: #34D399' if value > 0 else 'color: #FCA5A5'

    st.dataframe(table.style.format({'Gain (pp)': '{:+.2f}'}, na_rep='—').map(gain_color, subset=['Gain (pp)']), hide_index=True, width='stretch')
    if len(ordered) < len(selected):
        st.caption(f'{len(selected) - len(ordered)} configurations have no saved score for this metric.')
else:
    st.info('No saved scores for this architecture and metric.')

st.subheader('Across all architectures')
rec = [{'Architecture': r['architecture'], 'Method': model_method_name(r['method']), 'Score': num(r['metrics'].get(metric))} for r in rows]
if rec:
    grid = pd.DataFrame(rec)
    valid = grid.dropna(subset=['Score'])
    if not valid.empty:
        axes = alt.Chart(valid).encode(x=alt.X('Method:N', sort=[model_method_name(m) for m in METHODS], title=None, axis=alt.Axis(
    labelAngle=-35,
    labelLimit=250,
    labelOverlap=False,
    labelPadding=12,
    labelFontSize=12
)), y=alt.Y('Architecture:N', sort=ARCHITECTURES, title=None), tooltip=[alt.Tooltip('Architecture:N'), alt.Tooltip('Method:N'), alt.Tooltip('Score:Q', format='.2%')])
        heat = axes.mark_rect(stroke='#170F29', strokeWidth=1).encode(color=alt.Color('Score:Q', scale=alt.Scale(scheme='purples', domain=[0, 1]), legend=alt.Legend(format='.0%', title=SCORES[metric])))
        text = axes.mark_text(fontSize=11).encode(text=alt.Text('Score:Q', format='.1%'), color=alt.condition('datum.Score > 0.55', alt.value('white'), alt.value('#170F29')))
        st.altair_chart((heat + text).properties(height=320), width='stretch')
    with st.expander('View scores as table'):
        pivot = grid.pivot(index='Architecture', columns='Method', values='Score')
        st.dataframe(pivot.style.format('{:.2%}', na_rep='—'), width='stretch')

with st.expander('Experiment protocol'):
    st.write('Each configuration is compared with the original baseline of the same architecture. Some configurations change more than one training setting.')
    configurations = {
        'baseline': ('Original training configuration', 'Reference for comparison'),
        '01_sqrt_weights': ('Square-root class weights', 'Moderate class weighting'),
        '02_unweighted': ('Unweighted cross-entropy', 'Evaluate training without class weighting'),
        '03_max_length': ('256 to 512 tokens', 'Retain more text from long abstracts'),
        '04_more_epochs': ('5 epochs; 8 for LoRA', 'Evaluate extended training'),
        '05_oversampling': ('Training-only oversampling + unweighted loss', 'Increase minority-class representation; also changes loss'),
        '06_augmentation': ('Training-only text augmentation + weighted loss', 'Increase training data diversity')
    }
    st.dataframe([{'Method': model_method_name(k), 'Configuration': configurations[k][0], 'Purpose': configurations[k][1]} for k in METHODS], hide_index=True, width='stretch')


training_data_section(rows)
history_section(rows, arch)
experiment_exports()
