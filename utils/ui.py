import streamlit as st
import pandas as pd
from utils.common import *

MODEL_METHOD_NAMES = {
    'baseline': 'Baseline',
    '01_sqrt_weights': 'Square Root Weights',
    '02_unweighted': 'Unweighted Cross-Entropy',
    '03_max_length': 'Extended Context (512)',
    '04_more_epochs': 'Extended Training',
    '05_oversampling': 'Random Oversampling',
    '06_augmentation': 'Data Augmentation'
}


def model_method_name(method):
    return MODEL_METHOD_NAMES.get(method, method)


def model_display_name(model):
    model_id = model['id'] if isinstance(model, dict) else model
    if not isinstance(model_id, str):
        return model_id
    architecture, separator, method = model_id.partition('::')
    if not separator or method not in MODEL_METHOD_NAMES:
        return model_id
    return f'{architecture} — {model_method_name(method)}'


def model_display_text(text):
    if not isinstance(text, str):
        return text
    for architecture in ARCHITECTURES:
        for method in MODEL_METHOD_NAMES:
            model_id = f'{architecture}::{method}'
            text = text.replace(model_id, model_display_name(model_id))
    return text



def data():
    c=catalog()
    if not c['models']:
        st.warning('Catalog is not ready. Run `python -m scripts.prepare_app` in the project root.');st.stop()
    return c


def header(kicker,title,desc):
    st.subheader(title);st.caption(desc)


def metric_table(rows):
    return pd.DataFrame([{'Variant':model_display_name(r),'Architecture':r['architecture'],'Method':model_method_name(r['method']),'Tier':r['tier'],'Validation F1':r['metrics'].get('validation_macro_f1'),'Accuracy':r['metrics'].get('accuracy'),'Macro-F1':r['metrics'].get('macro_f1'),'Macro recall':r['metrics'].get('macro_recall'),'Macro precision':r['metrics'].get('macro_precision'),'ROC-AUC':r['metrics'].get('macro_roc_auc_ovr'),'Correct':r['metrics'].get('correct_cases'),'Test N':r['metrics'].get('test_cases')} for r in rows])


def show_table(rows):
    f=metric_table(rows)
    st.dataframe(f,hide_index=True,width='stretch',column_config={k:st.column_config.NumberColumn(format='%.4f') for k in ['Validation F1','Accuracy','Macro-F1','Macro recall','Macro precision','ROC-AUC']})


def stat_cards(row):
    keys=['validation_macro_f1','accuracy','macro_f1','macro_roc_auc_ovr']; cols=st.columns(4)
    for col,key in zip(cols,keys):
        with col:
            with st.container(border=True):
                st.metric(SCORES[key],pct(row['metrics'].get(key)))


def choose_variant(rows,key='variant'):
    if not rows: st.info('No variants match the current filter.');st.stop()
    by_id={r['id']:r for r in rows}
    return by_id[st.selectbox('Model variant',list(by_id),format_func=model_display_name,key=key)]


def figure_browser(figures,key='fig'):
    if not figures: st.info('No matching saved figures.');return
    cats=sorted({f['category'] for f in figures});cat=st.selectbox('Visualization category',cats,key=key+'cat')
    items=[f for f in figures if f['category']==cat]
    # Use a single selection, not tabs that execute all content.
    chosen=st.selectbox('Figure',items,format_func=lambda f:f['title'],key=key+'image')
    st.subheader(chosen['title']);st.markdown(f"![{chosen['title']}]({chosen['url']})")
    st.caption(f"Saved visualization · {chosen['size_kb']} KB web copy · Original: {chosen['source']}")
