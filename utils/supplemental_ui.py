from utils.ui import *
from utils.supplemental import *
import altair as alt


def table_download(frame, filename, key, formats=None):
    if frame.empty:
        st.caption('No saved table available.')
        return
    st.dataframe(frame, hide_index=True, width='stretch', column_config=formats or {})
    st.download_button('Download table', frame.to_csv(index=False).encode('utf-8'),
                       file_name=filename, mime='text/csv', key=key)


def saved_table(path, key, rename=None):
    frame = csv_file(path)
    if rename: frame = frame.rename(columns=rename)
    table_download(frame, path.name, key)


def eda_details(name):
    tables = EDA / 'tables'
    if name == 'Overview':
        with st.expander('Detailed dataset statistics'):
            summary = json_file(EDA / 'eda_summary.json', {})
            if summary:
                cols = st.columns(4)
                for col, title, key in zip(cols, ['Total abstracts', 'Official train', 'Official test', 'Imbalance ratio'], ['total_abstracts', 'train_abstracts', 'test_abstracts', 'imbalance_ratio_largest_to_smallest']):
                    value = summary.get(key)
                    col.metric(title, f'{value:,.2f}:1' if key.startswith('imbalance') and value is not None else f'{value:,}' if value is not None else '—', border=True)
            st.markdown('**Train/test class balance**')
            saved_table(tables / 'train_test_class_balance.csv', 'eda_balance')
            st.markdown('**Label mapping**')
            saved_table(tables / 'label_mapping.csv', 'eda_labels')
            if summary:
                st.download_button('Download EDA summary', json.dumps(summary, indent=2).encode(), 'eda_summary.json', 'application/json', key='eda_summary')
    elif name == 'Data quality':
        overlap = csv_file(IMP / 'tables/split_overlap_audit.csv')
        st.warning('The official split contains repeated abstracts and conflicting labels. Retaining the official test set does not make evaluation leakage-free.')
        with st.expander('Training, validation and test overlap'):
            if not overlap.empty:
                for col, record in zip(st.columns(3), overlap.to_dict('records')):
                    col.metric(record['split_pair'].title(), f"{record['shared_unique_normalized_abstracts']:,}", border=True)
                table_download(overlap, 'split_overlap_audit.csv', 'eda_overlap')
                st.caption('Counts are pairwise shared unique normalized abstracts after the validation split; they are not disjoint and should not be summed.')
            else: st.caption('No saved split overlap audit available.')
        with st.expander('Repeated and conflicting abstract groups'):
            for title, filename in [('Original train/test overlap', 'cross_split_repeated_abstracts.csv'), ('Conflicting labels', 'conflicting_label_abstracts.csv')]:
                frame = csv_file(tables / filename)
                st.markdown(f'**{title}**')
                if not frame.empty and {'row_count','unique_labels','unique_splits'} <= set(frame.columns):
                    st.caption(f'{len(frame):,} groups. Raw abstract text is omitted.')
                    grouped = frame.groupby(['row_count','unique_labels','unique_splits'], dropna=False).size().reset_index(name='Groups')
                    table_download(grouped, filename.replace('.csv','_summary.csv'), 'eda_groups_'+filename)
                else: st.caption('No saved group details available.')
    elif name == 'Text features':
        with st.expander('Text feature statistics'):
            st.markdown('**Overall summary**')
            saved_table(tables / 'text_feature_summary_overall.csv', 'eda_text_summary', {'Unnamed: 0':'Feature'})
            st.markdown('**Median features by medical category**')
            saved_table(tables / 'text_feature_medians_by_class.csv', 'eda_text_medians')
    elif name == 'Vocabulary':
        with st.expander('Vocabulary frequency tables'):
            choice = st.radio('Training vocabulary', ['Unigrams','Bigrams','Trigrams'], horizontal=True, key='eda_vocab_kind')
            saved_table(tables / f'top_{choice.lower()}_train.csv', 'eda_vocab_table')


def training_data_section(rows):
    with st.expander('Training sample distribution and token length'):
        frame = csv_file(IMP / 'tables/training_sample_counts.csv')
        if not frame.empty:
            names = {'original':'Original', 'oversample':'Random Oversampling', 'augment':'Data Augmentation'}
            for col, (key, label) in zip(st.columns(3), names.items()):
                col.metric(label, f'{frame[key].sum():,}', border=True)
            chart = frame.rename(columns=names).melt(id_vars='class', value_vars=list(names.values()), var_name='Configuration', value_name='Samples')
            st.altair_chart(alt.Chart(chart).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y('class:N', sort=CLASSES, title=None, axis=alt.Axis(labelLimit=250)),
                yOffset='Configuration:N', x=alt.X('Samples:Q'),
                color=alt.Color('Configuration:N', scale=alt.Scale(domain=list(names.values()), range=['#94A3B8','#B794F6','#22D3EE'])),
                tooltip=['class:N','Configuration:N','Samples:Q']).properties(height=300), width='stretch')
            table_download(frame.rename(columns={**names,'class':'Category','augmented_added':'Added by augmentation'}), 'training_sample_counts.csv', 'exp_sample_counts')
            st.caption('Oversampling and augmentation apply to training data only. Validation and test sets are unchanged.')
        else: st.caption('No saved training sample counts available.')
        st.markdown('**Token length audit — training abstracts**')
        tokens = token_audit(rows)
        if not tokens.empty:
            table_download(tokens.rename(columns={'training_samples':'Training samples','median_tokens':'Median tokens','over_256':'Over 256','over_512':'Over 512','over_256_percent':'Over 256 (%)','over_512_percent':'Over 512 (%)'}), 'token_length_audit.csv', 'exp_tokens')
            st.caption('Tokenizer-specific measurements from Extended Context runs. Percent columns are already on a 0–100 scale.')
        else: st.caption('No saved token length audit available.')


def history_section(rows, architecture):
    with st.expander('Training history and run configuration'):
        subset = [r for r in rows if r['architecture'] == architecture]
        if not subset: return
        row = choose_variant(subset, 'supp_history_variant')
        history = training_history(row)
        if not history.empty:
            st.caption(training_history_source(row))
            candidates = ['loss','eval_loss','eval_accuracy','eval_macro_f1','eval_weighted_f1','eval_balanced_accuracy','eval_macro_precision','eval_macro_recall','learning_rate','grad_norm']
            options = [x for x in candidates if x in history and history[x].notna().any()]
            if options:
                key = st.selectbox('Training history metric', options, key='supp_history_metric')
                axis = 'epoch' if 'epoch' in history else 'step'
                frame = history[[axis,key]].dropna() if axis in history else pd.DataFrame()
                if not frame.empty:
                    st.altair_chart(alt.Chart(frame).mark_line(point=True, color='#B794F6').encode(x=alt.X(f'{axis}:Q', title=axis.title()), y=alt.Y(f'{key}:Q', title=key.replace('_',' ').title(), scale=alt.Scale(zero=False)), tooltip=[axis,key]).properties(height=280), width='stretch')
            table_download(history, 'training_history.csv', 'supp_history_csv')
        else:
            st.caption('No individual training log in this directory. Baseline histories may be stored under Models; saved training plots remain in Dataset & EDA → Model visuals.')
        st.markdown('**Saved run settings**')
        values = training_values(row)
        raw = raw_metrics(row)
        if values:
            st.dataframe([{'Setting':TRAINING[k], 'Value':str(v) if v is not None else training_missing_label(row, k)} for k,v in values.items()], hide_index=True, width='stretch')
        if row['method'] != 'baseline':
            cfg = json_file(experiment_dir(row)/'run_config.json', {})
            if cfg:
                st.json(cfg, expanded=False)
                st.download_button('Download run configuration', json.dumps(cfg, indent=2).encode(), 'run_config.json', 'application/json', key='supp_run_config')
        if raw:
            st.caption(training_metadata_source(row) + '. Missing measurements are not estimated.')
            st.download_button('Download original metrics JSON', json.dumps(raw, indent=2).encode(), 'metrics.json', 'application/json', key='supp_run_metrics')


def experiment_exports():
    with st.expander('Saved experiment comparison tables'):
        options = {'All improvement runs':'all_experiment_results.csv','Final comparison':'final_comparison.csv','Best configuration per model':'best_configuration_per_model.csv','Original baselines':'original_baselines.csv','Accuracy improvement':'accuracy_improvement.csv','Macro-F1 improvement':'macro_f1_improvement.csv','Remaining experiments':'remaining_experiments.csv'}
        options.update({model_method_name(k):f'{k}_comparison.csv' for k in METHODS if k != 'baseline'})
        title = st.selectbox('Saved table', list(options), key='supp_exp_export')
        saved_table(IMP/'tables'/options[title], 'supp_exp_export_csv')
        st.caption('These are original notebook exports. File 04 uses the original BioMedBERT-LoRA evaluation for its baseline, while the app leaderboard uses the saved merged FP16 evaluation where configured. Small differences in gains are expected.')


def advanced_section(rows):
    with st.expander('Advanced evaluation metrics'):
        records = []
        derived_count = 0
        for row in rows:
            values, derived = advanced_metrics(row)
            records.append({'Variant':model_display_name(row), **{ADVANCED[k]:values.get(k) for k in ADVANCED}, 'Recovered / recomputed metrics': ', '.join(ADVANCED[k] for k in derived) or '—'})
            derived_count += bool(derived)
        frame = pd.DataFrame(records)
        if frame.empty:
            st.caption('No variants match the current filters.'); return
        title = st.selectbox('Advanced metric', list(ADVANCED.values()), key='supp_advanced_metric')
        key = next(k for k,v in ADVANCED.items() if v == title)
        plot = frame[['Variant', title]].dropna().sort_values(title, ascending=key=='log_loss').head(10)
        if not plot.empty:
            fmt = '.2%' if key in FRACTIONS else '.4f'
            st.altair_chart(alt.Chart(plot).mark_bar(color='#B794F6', cornerRadiusEnd=4).encode(x=alt.X(f'{title}:Q', axis=alt.Axis(format=fmt)), y=alt.Y('Variant:N', sort=plot['Variant'].tolist(), title=None, axis=alt.Axis(labelLimit=500)), tooltip=['Variant:N',alt.Tooltip(f'{title}:Q',format=fmt)]).properties(height=max(150,len(plot)*36)), width='stretch')
        else: st.caption('No saved values for this metric.')
        formats = {ADVANCED[k]:st.column_config.NumberColumn(format='percent' if k in FRACTIONS else '%.4f') for k in ADVANCED}
        table_download(frame, 'advanced_evaluation_metrics.csv', 'supp_advanced_csv', formats)
        st.caption(f'Log loss is lower-is-better; other metrics are higher-is-better. Average precision is not trapezoidal PR-AUC. MCC and Kappa may be negative. {derived_count} variants include explicitly marked metrics recovered from training logs or recomputed from saved predictions or confusion matrices. Notebook 02 fallback validation values use the displayed six-decimal precision. Missing values remain blank.')


def lora_comparison():
    with st.expander('BioMedBERT-LoRA — original vs merged FP16'):
        versions = {'Original LoRA':json_file(LORA/'biomedbert_lora_test_metrics.json', {}), 'Merged FP16':json_file(LORA/'biomedbert_lora_fp16_test_metrics.json', {})}
        keys = ['accuracy','macro_f1','macro_precision','macro_recall','weighted_f1','macro_roc_auc_ovr','macro_average_precision_ovr']
        records = []
        for name, raw in versions.items():
            if not raw: continue
            cm = raw.get('confusion_matrix', [])
            records.append({'Evaluation':name, **{k:num(raw.get(k)) for k in keys}, 'Correct cases':sum(cm[i][i] for i in range(len(cm))) if cm else None})
        table_download(pd.DataFrame(records), 'lora_precision_comparison.csv', 'supp_lora_compare', {k:st.column_config.NumberColumn(format='percent') for k in keys})
        classes = []
        for version, raw in versions.items():
            for label in CLASSES:
                record = raw.get('classification_report',{}).get(label)
                if record: classes.append({'Evaluation':version,'Category':label.title(),**record})
        if classes:
            st.markdown('**Class-wise precision comparison**')
            table_download(pd.DataFrame(classes), 'lora_precision_classwise.csv', 'supp_lora_classes', {k:st.column_config.NumberColumn(format='percent') for k in ['precision','recall','f1-score']})
        for title, file in [('Before merge comparison','model_comparison_before_quantization.csv'),('Saved comparison including FP16','model_comparison.csv')]:
            st.markdown(f'**{title}**')
            saved_table(LORA/file, 'supp_lora_'+file)
        st.caption('Two numerical precision evaluations of the same trained LoRA baseline, not additional trained variants. No speed or quality improvement is inferred from this small difference.')


def class_details(row):
    with st.expander('Additional class metrics and saved prediction records'):
        cm = row.get('confusion_matrix')
        if cm:
            n = sum(map(sum,cm))
            records = []
            for i,label in enumerate(row['label_map']):
                tp = cm[i][i]; fn = sum(cm[i])-tp; fp = sum(r[i] for r in cm)-tp; tn = n-tp-fn-fp
                records.append({'Category':label.title(),'True positive':tp,'True negative':tn,'False positive':fp,'False negative':fn,'Specificity':tn/(tn+fp) if tn+fp else None})
            table_download(pd.DataFrame(records), 'additional_class_metrics.csv', 'supp_class_specificity', {'Specificity':st.column_config.NumberColumn(format='percent')})
            st.caption('One-vs-rest counts and specificity derived from the selected saved confusion matrix.')
        raw = raw_metrics(row)
        report = raw.get('classification_report')
        if not report and row['method'] != 'baseline': report = json_file(experiment_dir(row)/'classification_report.json', {})
        if isinstance(report,dict) and report:
            records = [{'Category':k,**v} for k,v in report.items() if isinstance(v,dict)]
            table_download(pd.DataFrame(records), 'classification_report.csv', 'supp_class_report', {k:st.column_config.NumberColumn(format='percent') for k in ['precision','recall','f1-score']})
        path = prediction_path(row)
        if path.is_file() and raw:
            st.download_button('Download saved test predictions', path.read_bytes(), 'test_predictions.csv', 'text/csv', key='supp_predictions')
        else: st.caption('No matching saved prediction file available.')


def training_resources(rows):
    with st.expander('Training resources and model parameters'):
        frame = pd.DataFrame([{'Variant':model_display_name(r), **{TRAINING[k]:v for k,v in training_values(r).items()}} for r in rows])
        if frame.empty or len(frame.columns)==1:
            st.caption('No training resource records available.'); return
        choices = [TRAINING[k] for k in ['training_minutes','elapsed_minutes_this_session','peak_gpu_memory_mb','total_parameters','trainable_parameters','trainable_percent','effective_batch_size','num_train'] if TRAINING[k] in frame]
        if choices:
            title = st.selectbox('Compare training measurements', choices, key='supp_training_metric')
            plot = frame[['Variant',title]].dropna().sort_values(title).head(10)
            if not plot.empty:
                st.altair_chart(alt.Chart(plot).mark_bar(color='#B794F6', cornerRadiusEnd=4).encode(x=alt.X(f'{title}:Q'),y=alt.Y('Variant:N',sort=plot['Variant'].tolist(),title=None,axis=alt.Axis(labelLimit=500)),tooltip=['Variant:N',alt.Tooltip(f'{title}:Q',format=',.2f')]).properties(height=max(150,len(plot)*36)), width='stretch')
            else: st.caption('No saved measurement for the selected variants.')
        display = frame.copy()
        for k, title in TRAINING.items():
            if title in display and display[title].isna().any():
                display[title] = [format(v, '.15g') if pd.notna(v) else training_missing_label(row, k)
                                  for row, v in zip(rows, display[title])]
        display['Source / recovery status'] = [training_metadata_source(row) for row in rows]
        table_download(display, 'training_resources.csv', 'supp_training_csv')
        st.caption('Training measurements are from saved Kaggle runs, not local CPU inference. Session elapsed time differs from training time; GPU allocated memory is not total device memory. Not recorded means the baseline notebooks did not capture that measurement. Unavailable means the corresponding data has not been verified. Baseline history may be recovered from Notebook 02 at displayed precision; original logs take priority. LoRA file size includes the merged FP16 model and tokenizer. Notebook 02/03 effective batch size is the configured batch × accumulation; Notebook 04 also multiplies by world size. These definitions may differ. Hardware and session conditions may differ.')


def export_verification():
    with st.expander('Experiment output verification'):
        summary = json_file(AUDIT/'export_summary.json', {})
        shared = csv_file(AUDIT/'shared_output_inventory.csv')
        inv = csv_file(AUDIT/'experiment_inventory.csv')
        if summary:
            a,b,c = st.columns(3)
            a.metric('Expected experiments',summary.get('expected_experiments','—'),border=True)
            b.metric('Passed file audit',summary.get('experiments_passing_file_audit','—'),border=True)
            c.metric('Shared outputs present',f"{shared['present'].astype(str).str.lower().eq('true').sum()}/{len(shared)}" if 'present' in shared else '—',border=True)
            st.caption('Historical Notebook 05 export audit; file presence is not weight-integrity or inference verification.')
        choices = {'Experiment inventory':'experiment_inventory.csv','Shared output inventory':'shared_output_inventory.csv','Recovered successful metrics':'recovered_successful_metrics.csv','Validation ranking':'validation_ranking.csv'}
        title = st.selectbox('Export audit table',list(choices),key='supp_audit_table')
        saved_table(AUDIT/choices[title],'supp_audit_csv')
        if summary:
            st.download_button('Download export summary',json.dumps(summary,indent=2).encode(),'export_summary.json','application/json',key='supp_audit_json')
        st.caption('Operational archive and file-organization reports are retained on disk; they are not additional experimental runs.')
