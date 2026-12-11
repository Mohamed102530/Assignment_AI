# NLP Sentiment Analysis Assignment

## Setup
1. Use Python 3.10 or 3.11 in a clean virtual/conda environment.
2. Install: `pip install -r requirements.txt`
3. Download the Kaggle dataset and place `Corona_NLP_train.csv` next to the notebook.
4. Open `sentiment_analysis.ipynb` and run cells from top to bottom.
5. For the final experiment, set `BERT_TRAIN_LIMIT = None`. For a quick CPU pipeline test, set it to `3000`. CUDA GPU is strongly recommended for full DistilBERT training.
6. Start the UI: `streamlit run app.py`

## Important
- The notebook creates and saves the trained models; no pretrained fine-tuned sentiment model is bundled.
- `Corona_NLP_test.csv` is optional; this notebook uses a stratified held-out split from the training CSV for comparable evaluation.
- The notebook reports measured class balance and model metrics after execution. Fill the conclusion with the actual best model from `evaluation_results.csv`.
- Install packages in the same Python environment used by Jupyter and Streamlit.
