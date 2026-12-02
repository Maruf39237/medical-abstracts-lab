from pathlib import Path
from utils.ui import *
from utils.supplemental_ui import eda_details

c = data()
figures = c['figures']
dataset = [f for f in figures if f['group'] == 'Dataset EDA']
model_figures = [f for f in figures if f['group'] != 'Dataset EDA']
st.title('Dataset & EDA 📊')
st.markdown('#### Explore class distributions, text features, vocabulary and model evaluation figures.')
for col, name, value in zip(st.columns(3), ['Target classes', 'Dataset figures', 'Model figures'], [len(c['labels']), len(dataset), len(model_figures)]):
    with col:
        with st.container(border=True):
            st.metric(name, value)

names = ['Overview', 'Data quality', 'Text features', 'Vocabulary', 'Model visuals']

def dataset_tab(f):
    category = f['category']
    if category == 'Data quality': return 'Data quality'
    if category == 'Vocabulary & language': return 'Vocabulary'
    if category in ('Dataset & class balance',): return 'Overview'
    return 'Text features'

def show_gallery(items, key, first=True):
    if not items:
        st.info('No saved figures in this section.')
        return
    by_url = {f['url']: f for f in items}
    options = list(by_url)
    def display(url):
        f = by_url[url]
        title = model_display_text(f['title'])
        parent = model_method_name(model_display_name(Path(f['source']).parent.name))
        return f"{title} · {parent}" if sum(x['title']==f['title'] for x in items)>1 else title
    all_key = key + '_all'

    if key not in st.session_state:
        st.session_state[key] = options[:1] if first else []

    previous_options = st.session_state.get(key + '_options')
    current = [url for url in st.session_state[key] if url in options]
    if previous_options is not None and previous_options != options and not current and first:
        current = options[:1]
    st.session_state[key + '_options'] = options
    st.session_state[key] = current

    st.session_state[all_key] = (
        set(st.session_state[key]) == set(options)
    )

    def update_select_all():
        st.session_state[all_key] = (
            set(st.session_state[key]) == set(options)
        )

    def update_selection():
        st.session_state[key] = (
            options.copy() if st.session_state[all_key] else []
        )

    selected = st.multiselect(
        'Choose visualizations',
        options,
        format_func=display,
        key=key,
        on_change=update_select_all
    )

    st.checkbox(
        'Show all in this section',
        key=all_key,
        on_change=update_selection
    )
    st.caption(f'{len(selected)} of {len(options)} figures selected.')
    if not selected:
        st.caption('Select one or more figures to view them.')
    elif len(selected) > 12:
        st.caption('Displaying many figures may increase browser memory usage.')

    for url in selected:
        f = by_url[url]
        with st.container(border=True):
            title = display(url)
            st.markdown(f"**{title}**")
            st.markdown(f"![{title}]({f['url']})")
            filename = Path(f['url']).name
            web_path = ROOT / 'static' / 'figures' / filename
            if web_path.is_file():
                st.download_button('Download figure (web copy)', data=web_path.read_bytes(), file_name=filename, mime='image/png', key=f'{key}_download_{filename}')

for tab, name in zip(st.tabs(names), names):
    with tab:
        if name == 'Overview':
            with st.expander('Dataset tables'):
                for title, key in [('Dataset overview','overview'), ('Class distribution','distribution')]:
                    st.markdown(f'**{title}**')
                    if c.get(key): st.dataframe(c[key], hide_index=True, width='stretch')
                    else: st.caption('No saved table available.')
        if name == 'Data quality':
            with st.expander('Data quality table'):
                if c.get('quality'): st.dataframe(c['quality'], hide_index=True, width='stretch')
                else: st.caption('No saved table available.')
        eda_details(name)
        if name == 'Model visuals':
            groups = list(dict.fromkeys(f['group'] for f in model_figures))
            if groups:
                group = st.selectbox('Experiment group', ['All', *groups], key='eda_model_group')
                items = [f for f in model_figures if group == 'All' or f['group'] == group]
                categories = sorted({f['category'] for f in items})
                category = st.selectbox('Figure category', ['All', *categories], key='eda_model_category')
                show_gallery([f for f in items if category == 'All' or f['category'] == category], 'gallery_model')
            else: st.info('No model figures found.')
        else:
            show_gallery([f for f in dataset if dataset_tab(f) == name], 'gallery_'+name, first=True)
            
