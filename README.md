# Arabic Sentiment Analysis

Binary sentiment classification (positive / negative) of Arabic reviews, comparing four classical machine learning models on TF-IDF features.

## Results

Held-out test set: 66,000 reviews (80/20 split, `random_state=42`).

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 0.8614   |
| Linear SVM          | 0.8613   |
| Naive Bayes         | 0.8344   |
| Random Forest       | 0.8268   |

Logistic Regression reached 0.86 precision, recall, and F1-score (macro average). Its lead over the Linear SVM (0.0001) is too small to mean anything: treat the two as tied. Random Forest, the heaviest model, performed worst.

## Dataset

[330k Arabic Sentiment Reviews](https://www.kaggle.com/datasets/abdallaellaithy/330k-arabic-sentiment-reviews) (Kaggle). It is not included in this repository.

| Label        | Reviews |
|--------------|---------|
| Positive (1) | 166,853 |
| Negative (0) | 163,147 |

The classes are balanced, so accuracy is a reasonable headline metric.

## Pipeline

1. **Cleaning:** lowercasing, removing Arabic diacritics, digits, punctuation, and non-Arabic characters.
2. **Normalization:** unifying alef forms, `ى → ي`, `ؤ/ئ → ء`, `ة → ه`.
3. **Stopword removal:** NLTK Arabic stopword list.
4. **Features:** TF-IDF, 5,000 features.
5. **Models:** Multinomial Naive Bayes, Logistic Regression, LinearSVC, Random Forest (200 trees).
6. **Evaluation:** accuracy, precision, recall, F1-score.

## Run it

```bash
pip install pandas scikit-learn nltk matplotlib jupyter
```

1. Download the dataset from Kaggle and save it as `arabic_sentiment_reviews.csv`.
2. Open `arabic-sentiment-analysis/notebooks/Sentiment _ Arabic.ipynb`.
3. Update the CSV path in the second cell.
4. Run all cells in order.

## Known limitations

- **Data leakage:** the TF-IDF vectorizer is fitted on the full dataset before the train/test split, so test-set vocabulary and document frequencies influence the features. The reported scores may be slightly optimistic.
- **Negation:** the stopword list may remove negation words such as `لا`, `لم`, and `ما`, which carry sentiment.
- **Language:** many reviews read like machine-translated product reviews. Performance on Egyptian or other dialects has not been tested.
- **Features:** only unigrams; word order and context are ignored.

## Next steps

- Split first, then fit TF-IDF on the training data only.
- Keep negation words and try bigrams.
- Add error analysis on misclassified examples.
- Compare against an Arabic transformer such as AraBERT.

## Author

**Yahya Eid Hassan El-Samman**
[GitHub](https://github.com/yahia1610) · [LinkedIn](https://www.linkedin.com/in/yahya-el-samman-1aa165450)
