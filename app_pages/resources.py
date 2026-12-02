from utils.ui import *
from utils.supplemental_ui import training_resources, export_verification
import psutil
import altair as alt
from html import escape

c = data()
rows = c['models']
ready = [r for r in rows if available(r)]
st.title('Resources & Readiness 🖥️')
st.markdown('#### Explore model availability, memory usage and inference performance.')

cols = st.columns(2)
cols[0].metric('Available variants', f'{len(ready)}/{len(rows)}', border=True)
cols[1].metric('App memory usage', f'{psutil.Process().memory_info().rss/1024**2:.0f} MiB', border=True)

st.subheader('Model inventory')
left, right = st.columns(2)
with left:
    arch = st.selectbox('Architecture', ['All', *ARCHITECTURES])
with right:
    tier = st.selectbox('Resource tier', ['All', *dict.fromkeys(TIERS.values())])
selected = [r for r in rows if (arch == 'All' or r['architecture'] == arch) and (tier == 'All' or r['tier'] == tier)]
records = [{'Variant': model_display_name(r), 'Architecture': r['architecture'], 'Resource tier': r['tier'], 'Model disk size (MiB)': r['size_mb'], 'Artifact type': r['model_type'], 'Availability': 'Available' if available(r) else 'Unavailable'} for r in selected]
if records:
    inventory = pd.DataFrame(records)
    st.dataframe(inventory.drop(columns='Architecture'), hide_index=True, width='stretch', column_config={'Model disk size (MiB)': st.column_config.NumberColumn(format='%.1f')})
    disk = inventory.dropna(subset=['Model disk size (MiB)']).sort_values('Model disk size (MiB)')
    if not disk.empty:
        with st.expander('Compare model disk sizes'):
            plot = alt.Chart(disk).mark_bar(color='#B794F6', cornerRadiusEnd=4).encode(x=alt.X('Model disk size (MiB):Q'), y=alt.Y('Variant:N', sort=disk['Variant'].tolist(), title=None, axis=alt.Axis(labelLimit=500)), tooltip=['Variant:N', alt.Tooltip('Model disk size (MiB):Q', format='.1f')])
            st.altair_chart(plot.properties(height=max(150, len(disk) * 28)), width='stretch')
    st.caption('Artifact size is disk usage, not RAM. Adapter sizes exclude shared base weights. Catalog resource tiers are estimates.')
else:
    st.info('No model variants match these filters.')

st.subheader('Local inference checks')
bench = ROOT / 'Results/Reports/inference_smoke_test.csv'
if bench.is_file():
    measured = pd.read_csv(bench)
    measured = measured[measured['id'].isin([r['id'] for r in selected])].copy()
    passed = measured[measured['ok'].astype(str).str.lower() == 'true']
    if not measured.empty:
        st.caption(f'{len(passed)} of {len(measured)} recorded checks succeeded for the selected filters.')
        for col, key, label, unit in zip(st.columns(2), ['inference_ms', 'worker_peak_rss_mb'], ['Lowest measured inference latency', 'Lowest sampled worker RAM'], ['ms', 'MiB']):
            numeric = passed.dropna(subset=[key]).sort_values(key)
            with col:
                with st.container(border=True):
                    if not numeric.empty:
                        winner = numeric.iloc[0]
                        st.metric(label, f'{winner[key]:.1f} {unit}')
                        name = escape(model_display_name(winner['id'])).replace(' — ', ' — <br>', 1)
                        st.markdown(f'<div style="text-align:center;padding-bottom:12px">{name}</div>', unsafe_allow_html=True)
                    else:
                        st.metric(label, '—')
        if not passed.empty:
            choices = {'Inference latency (ms)': 'inference_ms', 'Peak worker RAM (MiB)': 'worker_peak_rss_mb'}
            label = st.radio('Compare resource measurements', list(choices), horizontal=True)
            key = choices[label]
            plot = passed.dropna(subset=[key]).sort_values(key).copy()
            if not plot.empty:
                plot['Variant'] = plot['id'].map(model_display_name)
                n = st.slider('Show lowest measured variants', 1, len(plot), min(10, len(plot)), key='resource_chart_n') if len(plot) > 1 else 1
                plot = plot.head(n)
                bars = alt.Chart(plot).encode(x=alt.X(f'{key}:Q', title=label, scale=alt.Scale(domain=[0, max(1, float(plot[key].max()) * 1.2)])), y=alt.Y('Variant:N', sort=plot['Variant'].tolist(), title=None, axis=alt.Axis(labelLimit=500)), tooltip=[alt.Tooltip('Variant:N'), alt.Tooltip(f'{key}:Q', title=label, format='.1f')])
                st.altair_chart((bars.mark_bar(color='#B794F6', cornerRadiusEnd=4) + bars.mark_text(align='left', dx=5, color='#F3EEFF').encode(text=alt.Text(f'{key}:Q', format='.1f'))).properties(height=max(150, len(plot) * 36)), width='stretch')
        display = measured.copy()
        display['id'] = display['id'].map(model_display_name)
        display['ok'] = display['ok'].astype(str).str.lower().map(lambda x: 'Passed' if x == 'true' else 'Failed')
        display = display.rename(columns={'id': 'Variant', 'ok': 'Status', 'inference_ms': 'Inference (ms)', 'worker_peak_rss_mb': 'Peak worker RAM (MiB)', 'load_seconds': 'Load time (s)', 'total_seconds': 'Total time (s)', 'label': 'Predicted category', 'token_count': 'Tokens', 'truncated': 'Truncated'})
        with st.expander('View all recorded inference checks'):
            st.dataframe(display, hide_index=True, width='stretch')
        st.caption('Single-abstract local inference checks, not a comprehensive CPU benchmark. Cold-start times are separate. Failed checks are excluded from measurement rankings.')
    else:
        st.info('No recorded inference checks match these filters.')
else:
    st.info('Local inference measurements are not available.')

training_resources(selected)
export_verification()

with st.expander('Execution policy'):
    a, b = st.columns(2)
    a.metric('Model workers per app', 1, border=True)
    b.metric('Cached model objects', 0, border=True)
    st.caption('The app runs one inference worker at a time and does not retain model objects between requests. The RAM guard is best effort.')

warnings = c.get('warnings', [])
if warnings:
    with st.expander('Preparation warnings'):
        st.dataframe({'Warning': [model_display_text(w) for w in warnings]}, hide_index=True, width='stretch')
st.caption('Availability is a file/source check, not checkpoint integrity verification. Memory and timing vary by device and input.')
