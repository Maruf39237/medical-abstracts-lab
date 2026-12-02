from utils.ui import *
import streamlit as st

st.title('About & Methodology ℹ️')
st.markdown('#### Explore the project objectives, experimental methodology, evaluation process and limitations.')

st.divider()


st.subheader('Project Overview')

st.markdown("""
Medical Abstracts Lab is an NLP-based classification experiment
designed to compare transformer-based language models for
medical abstract classification.

The main objective is to evaluate how different model
architectures and training configurations influence classification
performance, computational efficiency, inference speed,
and memory consumption.

The experiment focuses on identifying the trade-offs between
classification performance and computational resource requirements
rather than selecting models based solely on accuracy.
""")


for col, name, value in zip(
    st.columns(4),
    [
        'Architectures',
        'Configurations',
        'Model variants',
        'Medical categories'
    ],
    [6, 7, 42, 5]
):
    with col:
        with st.container(border=True):
            st.metric(name, value)


st.divider()


st.subheader('Dataset')

st.markdown("""
The experiment uses the `imSchopf/medical_abstracts` dataset,
which contains medical abstracts assigned to five mutually
exclusive medical condition categories:

1. Neoplasms
2. Digestive system diseases
3. Nervous system diseases
4. Cardiovascular diseases
5. General pathological conditions

Each abstract is assigned a single target category, making this
a multiclass text classification task.

The official test split is retained for consistent model
evaluation and comparison. Validation data is created from
the original training split using stratified sampling.

The saved EDA identifies repeated abstracts and conflicting labels.
The original train/test split shares normalized abstract groups,
and overlap remains after the validation split. See Dataset & EDA
for the saved counts and split-overlap audit.
""")

st.link_button(
    'Explore Dataset on Hugging Face',
    'https://huggingface.co/datasets/TimSchopf/medical_abstracts'
)


st.divider()


st.subheader('Model Architectures')

st.markdown("""
Six transformer-based model architectures are included
in this experiment:
""")

architectures = [
    (
        'BERT-Tiny',
        'A compact BERT model with low computational requirements.'
    ),
    (
        'TinyBERT',
        'A lightweight model developed through knowledge distillation.'
    ),
    (
        'DistilBERT',
        'A distilled version of BERT with reduced model size.'
    ),
    (
        'MiniLM',
        'A compact transformer designed for efficient language understanding.'
    ),
    (
        'MobileBERT',
        'An optimized architecture designed for resource-constrained environments.'
    ),
    (
        'BioMedBERT-LoRA',
        'A biomedical language model adapted using parameter-efficient fine-tuning.'
    )
]

for group in (architectures[:3], architectures[3:]):
    for col, (name, desc) in zip(st.columns(3), group):
        with col:
            with st.container(border=True):
                st.markdown(f'**{name}**')
                st.write(desc)


st.divider()


st.subheader('Experimental Configurations')

st.markdown("""
Each architecture is evaluated using seven configurations
to examine the effects of different training strategies.
""")

configurations = [
    {
        'Configuration': 'Baseline',
        'Description': 'Original training configuration with a 256-token limit.'
    },
    {
        'Configuration': 'Square Root Weights',
        'Description': 'Moderates the effect of class imbalance using square-root class weighting.'
    },
    {
        'Configuration': 'Unweighted Cross-Entropy',
        'Description': 'Evaluates training without class weighting.'
    },
    {
        'Configuration': 'Extended Context (512)',
        'Description': 'Increases the maximum input length from 256 to 512 tokens.'
    },
    {
        'Configuration': 'Extended Training',
        'Description': 'Increases training from 3 to 5 epochs for standard models and from 6 to 8 epochs for BioMedBERT-LoRA.'
    },
    {
        'Configuration': 'Random Oversampling',
        'Description': 'Increases minority-class representation in the training data and uses unweighted cross-entropy.'
    },
    {
        'Configuration': 'Data Augmentation',
        'Description': 'Introduces training text variations while retaining weighted cross-entropy.'
    }
]

st.dataframe(
    pd.DataFrame(configurations),
    hide_index=True,
    width='stretch',
    row_height=65,
    height=500,
    column_config={
        'Configuration': st.column_config.TextColumn(
            'Configuration',
            width='medium'
        ),
        'Description': st.column_config.TextColumn(
            'Description',
            width='large'
        )
    }
)

st.markdown("""
Together, these configurations produce **42 distinct trained
model variants**.

FP32 and FP16 versions of the baseline BioMedBERT-LoRA model
represent different numerical precision formats of the same
trained model rather than separate training experiments.

The deployed baseline BioMedBERT-LoRA model uses the merged
checkpoint where available.
""")


st.divider()


st.subheader('Performance Evaluation')

st.markdown("""
Model performance is compared using the following evaluation
metrics:
""")

metrics = [
    {
        'Metric': 'Accuracy',
        'Description': 'Proportion of correctly classified abstracts.'
    },
    {
        'Metric': 'Precision',
        'Description': 'Proportion of predicted instances of a class that are correct.'
    },
    {
        'Metric': 'Recall',
        'Description': 'Proportion of actual instances of a class correctly identified.'
    },
    {
        'Metric': 'F1-score',
        'Description': 'Harmonic mean of precision and recall.'
    },
    {
        'Metric': 'Macro-F1',
        'Description': 'Unweighted average of F1-scores across all five classes.'
    },
    {
        'Metric': 'Macro Recall',
        'Description': 'Unweighted average of recall across all five classes.'
    },
    {
        'Metric': 'ROC-AUC',
        'Description': 'Measures class discrimination using predicted scores.'
    },
    {
        'Metric': 'Weighted F1 / precision / recall',
        'Description': 'Class metrics averaged in proportion to class support.'
    },
    {
        'Metric': 'Micro-F1',
        'Description': 'F1 calculated from pooled classification counts.'
    },
    {
        'Metric': 'Macro average precision (OvR)',
        'Description': 'Average one-vs-rest average precision across classes.'
    },
    {
        'Metric': 'Specificity',
        'Description': 'Fraction of negative instances correctly rejected in a one-vs-rest comparison.'
    },
    {
        'Metric': 'MCC / Cohen’s Kappa',
        'Description': 'Agreement measures accounting for class counts or expected chance agreement.'
    },
    {
        'Metric': 'Log loss',
        'Description': 'Negative mean log probability of the true category; lower is better.'
    },
    {
        'Metric': 'Correct Cases',
        'Description': 'Number of abstracts correctly classified.'
    },
    {
        'Metric': 'Confusion Matrix',
        'Description': 'Shows correct classifications and misclassifications across categories.'
    }
]

st.dataframe(
    pd.DataFrame(metrics),
    hide_index=True,
    width='stretch',
    row_height=55,
    height=540,
    column_config={
        'Metric': st.column_config.TextColumn(
            'Metric',
            width='medium'
        ),
        'Description': st.column_config.TextColumn(
            'Description',
            width='large'
        )
    }
)

with st.container(border=True):

    st.markdown('**Model Selection and Evaluation Policy**')

    st.markdown("""
    Validation Macro-F1 is used for model recommendations,
    while test metrics are reported for experimental comparison.
The leaderboard reports the saved merged FP16 baseline when
configured; original Notebook 04 comparisons use the original
LoRA evaluation. These are two evaluations of one trained variant.

    Saved evaluation metrics represent the original experiments
    and may differ from predictions produced using the current
    deployment precision.
    """)


st.divider()


st.subheader('Computational Efficiency')

st.markdown("""
Alongside classification performance, the experiment compares:

- Model artifact size on disk
- Saved training time, GPU allocated memory and parameter counts
- Model loading time
- Inference latency
- Total prediction time
- Sampled peak worker memory usage

These measurements help identify suitable models for different
computational environments and deployment requirements.

Training resources are reported separately from local inference
measurements. Only saved measurements are used.

Local resource measurements are based on a single-abstract
inference test rather than a comprehensive CPU benchmark.

Model artifact size and runtime memory usage represent
different resource requirements. Adapter-only artifact sizes
may exclude the shared pretrained model weights.

Actual inference speed and memory consumption may vary
depending on the hardware, input length and runtime environment.
""")


st.divider()


st.subheader('Prediction and Deployment')

st.markdown("""
The application supports both individual model prediction
and sequential comparison of multiple model variants.

Each model is loaded on demand into an isolated inference
process. The process closes after prediction, allowing
its allocated memory to be released.

No model is retained in memory between prediction requests.
This reduces persistent model memory consumption but may
increase model loading and cold-start latency.

Prediction scores are generated using the softmax function
across the five medical condition categories.

Inference is performed using PyTorch on the machine hosting
the application. Optional Hugging Face integration allows
model weights to be downloaded when required.
""")


st.divider()


st.subheader('Data Handling and Privacy')

st.markdown("""
Medical abstracts are processed by the application's inference
process and are not intentionally logged or permanently stored
by the application code.

Optional Hugging Face integration is used to download model
weights when required. Predictions are not sent to a hosted
Hugging Face inference endpoint.

Users should not enter private patient records, identifying
information or confidential medical documents.
""")


st.divider()


st.subheader('Limitations')

st.markdown("""
- The application is designed for medical abstract classification,
  not clinical diagnosis.

- The classification task is limited to five predefined
  medical condition categories.

- The official dataset includes repeated abstracts, overlapping
  normalized text across splits, and conflicting labels. Results
  may be affected by this overlap and should not be interpreted
  as leakage-free evaluation.

- Softmax scores are not calibrated clinical probabilities.

- Abstracts exceeding the configured token limit may be truncated.

- Classification performance may vary on text from other domains.

- Saved evaluation results may differ from predictions generated
  using a different numerical precision.

- Local inference measurements are based on a single-abstract
  test and should not be interpreted as comprehensive benchmarks.

- Inference speed and memory consumption may vary across devices.
""")

st.warning(
    'This application is intended for educational and experimental '
    'purposes only. It is not a clinical diagnosis tool.'
)