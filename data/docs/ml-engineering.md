# ML engineering

The intent classifier is a TF-IDF vectorizer with unigrams and bigrams, followed by logistic regression. It is trained with scikit-learn on the labelled examples in data/intents.csv.

Training uses a stratified 80/20 split with a fixed random seed, so results are reproducible. After evaluation the model is refit on all examples before it is saved.

Each training or evaluation run writes a JSON record to artifacts/runs with the parameters and metrics. You can diff those files or load them into a dashboard to compare experiments.

The model artifact is saved with joblib. The loader checks nothing beyond the file itself, so only load artifacts you produced or trust.

Before shipping a new model, check held-out accuracy against the previous run and confirm that the retrieval recall at k has not dropped.
