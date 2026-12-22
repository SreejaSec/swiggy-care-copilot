
# Part C: Ticket Text Classification

## Task 1: Text cleaning

### Text cleaning and preprocessing approach

The `clean_text(s)` function performs the following operations in order:

1. Converts text to lowercase.
2. Removes web addresses using regular expressions.
3. Removes user mentions.
4. Removes order references such as `order #ORD000123`.
5. Removes hashtags.
6. Removes punctuation and digits.
7. Tokenises the remaining text into words.

The `preprocess(s)` function additionally removes English stop words using scikit-learn's built-in English stop-word list and applies NLTK's Snowball English Stemmer.

### Five original tickets and their cleaned forms

| Original ticket | Cleaned form |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

### Stemming versus lemmatization

The selected technique is **stemming**, using NLTK's Snowball English Stemmer.

Examples of differences:

| Original word | Stemming | Lemmatization |
|---|---|---|
| delivered | deliv | deliver |
| charged | charg | charge |
| updating | updat | update |

Stemming was selected because it is fast, simple and reduces related word forms to common roots. This helps a ticket classifier recognise similar vocabulary across customer messages and supports efficient care-ticket routing.

### Cleaning validation

The cleaning function was tested on all 900 tickets.

- Empty cleaned tickets: 0
- URLs remaining: 0
- Digits remaining: 0
- Order references remaining: 0

## Task 2: Bag of Words and TF-IDF

### Bag of Words and TF-IDF matrices

Both matrices were built using the preprocessed ticket corpus.

| Measurement | Bag of Words | TF-IDF |
|---|---:|---:|
| Vocabulary size | 170 | 170 |
| Matrix shape | (900, 170) | (900, 170) |
| Percentage of zero cells | 96.1255% | 96.1255% |

The matrices contain 900 documents and 170 vocabulary terms. The high percentage of zero cells indicates that each ticket contains only a small subset of the complete vocabulary, resulting in sparse matrices.

### Manual TF-IDF calculation

The `tfidf_manual(corpus, doc_index, term)` function calculates TF-IDF using the specified formulas:

- TF = Number of occurrences of the term / Total terms in the document
- IDF = log(Total number of documents / Number of documents containing the term)
- TF-IDF = TF × IDF

**Selected ticket:**

Original ticket:

"I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed ticket:

`promis refund come account disappoint`

Selected term: `refund`

**Step-by-step calculation:**

1. Total documents = 900
2. Total terms in selected ticket = 5
3. Occurrences of `refund` = 1
4. Documents containing `refund` = 129

Term Frequency:

TF = 1 / 5 = 0.2000

Inverse Document Frequency:

IDF = log(900 / 129)

IDF = 1.9425823590

TF-IDF:

TF-IDF = 0.2000 × 1.9425823590

TF-IDF = **0.3885164718**

The result matches the output of the manually implemented `tfidf_manual()` function.

### Five highest-scoring terms

| Term | Manual TF-IDF score |
|---|---:|
| come | 0.7167037877 |
| promis | 0.5626821434 |
| account | 0.5225480043 |
| disappoint | 0.5079429773 |
| refund | 0.3885164718 |

## Task 3: Class balance

The ticket dataset contains 900 tickets distributed equally across six categories.

| Category | Number of tickets |
|---|---:|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |
| **Total** | **900** |

Each category represents 16.67% of the dataset. The dataset is balanced, so no category has a higher representation than another. Stratified train-test splitting will preserve this class distribution.

## Task 4: Classifier 1: TF-IDF + logistic regression

### Train-test split

The ticket dataset was split into 80% training data and 20% testing data using `random_state=42` and stratification on `category`.

| Dataset | Tickets |
|---|---:|
| Training | 720 |
| Testing | 180 |
| Total | 900 |

Each category has 120 training tickets and 30 testing tickets.

### Model configuration

- Text representation: TF-IDF
- N-gram range: (1, 2)
- Sublinear TF: True
- Classifier: Logistic Regression
- C: 5.0
- Maximum iterations: 3000
- Class weight: balanced
- Random state: 42

The TF-IDF vectoriser was fitted only on the training tickets to prevent data leakage.

### Per-class evaluation metrics

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.93 | 0.93 | 0.93 | 30 |
| food_quality | 1.00 | 0.97 | 0.98 | 30 |
| late_delivery | 0.94 | 0.97 | 0.95 | 30 |
| payment_failure | 0.94 | 1.00 | 0.97 | 30 |
| refund_status | 0.96 | 0.90 | 0.93 | 30 |
| wrong_or_missing_item | 0.97 | 0.97 | 0.97 | 30 |
| **Macro average** | **0.96** | **0.96** | **0.96** | **180** |

**Test macro-F1: 0.9554**

### Full 6 x 6 confusion matrix

Category order: app_or_account, food_quality, late_delivery, payment_failure, refund_status, wrong_or_missing_item.

| Actual / Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---:|---:|---:|---:|---:|---:|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Each confusion matrix row sums to 30, matching the true class count in the test set.

### Model saving

The fitted TF-IDF and Logistic Regression pipeline was saved as:

`models/ticket_tfidf_v1.pkl`

Test predictions were saved as:

`data/processed/ticket_tfidf_test_predictions.csv`

### Result

The classifier achieved a test macro-F1 of 0.9554, exceeding the required minimum of 0.85. It correctly classified 172 out of 180 test tickets, demonstrating strong performance across all six ticket categories.
## Task 5: Classifier 2: Sentence embeddings + a PyTorch network

**Sentence embedding model:** `all-MiniLM-L6-v2`

**Text preparation:** Tickets were lightly cleaned using `clean_text()` without stemming or stop-word removal.

**Embedding dimensions:**
- Training embeddings: `(720, 384)`
- Testing embeddings: `(180, 384)`
- The required 384-column assertion passed.

**Network architecture:**

- Input layer: `nn.Linear(384, 128)`
- ReLU activation
- Dropout: 0.30
- Hidden layer: `nn.Linear(128, 64)`
- ReLU activation
- Dropout: 0.20
- Output layer: `nn.Linear(64, 6)`

**Training configuration:**

| Parameter | Value |
|---|---|
| Optimiser | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 150 |
| Random state | 42 |
| Regularization | Dropout (0.30 and 0.20) |

Dropout was used to reduce overfitting by randomly disabling a proportion of neurons during training. The network was trained using raw logits and integer-encoded class labels.

**Training loss history:**

| Epoch | Training loss |
|---:|---:|
| 10 | 1.7319 |
| 20 | 1.5796 |
| 30 | 1.2867 |
| 40 | 0.8875 |
| 50 | 0.5547 |
| 60 | 0.3487 |
| 70 | 0.2297 |
| 80 | 0.1600 |
| 90 | 0.1387 |
| 100 | 0.1205 |
| 110 | 0.0954 |
| 120 | 0.0827 |
| 130 | 0.0644 |
| 140 | 0.0514 |
| 150 | 0.0565 |

**Test-set classification report:**

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.94 | 0.97 | 0.95 | 30 |
| food_quality | 1.00 | 0.97 | 0.98 | 30 |
| late_delivery | 1.00 | 0.97 | 0.98 | 30 |
| payment_failure | 0.97 | 1.00 | 0.98 | 30 |
| refund_status | 0.97 | 0.93 | 0.95 | 30 |
| wrong_or_missing_item | 0.97 | 1.00 | 0.98 | 30 |
| **Macro average** | **0.97** | **0.97** | **0.97** | **180** |

**Test macro-F1:** 0.9722

**Confusion matrix:**

Category order: `app_or_account`, `food_quality`, `late_delivery`, `payment_failure`, `refund_status`, `wrong_or_missing_item`.

| Actual \ Predicted | App | Food | Late | Payment | Refund | Wrong item |
|---|---:|---:|---:|---:|---:|---:|
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

**Training and overfitting analysis:**

The training loss decreased from 1.7319 at epoch 10 to 0.0565 at epoch 150, showing that the network learned the ticket patterns effectively. The high test macro-F1 of 0.9722 indicates strong performance on unseen tickets and no obvious evidence of severe overfitting from the available results; however, a direct training-versus-test metric comparison was not recorded.

**Saved files:**
- Model weights: `models/ticket_mlp_v
## Task 6: Compare and analyse

### Classifier comparison

| Metric | TF-IDF + Logistic Regression | Sentence Embeddings + PyTorch |
|---|---:|---:|
| Test macro-F1 | 0.9554 | **0.9722** |
| Test tickets | 180 | 180 |
| Correct predictions | 172 | 175 |
| Incorrect predictions | 8 | 5 |

The sentence-embedding PyTorch classifier achieved the higher macro-F1 score of 0.9722 compared with 0.9554 for TF-IDF and logistic regression. Therefore, the PyTorch classifier was selected for ticket routing in Parts E and F.

### Misclassified test tickets

The following five distinct tickets were misclassified by the selected PyTorch classifier.

| No. | Ticket text | True category | Predicted category | Likely cause |
|---:|---|---|---|---|
| 1 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | The wrong-item complaint competes with the refund complaint. |
| 2 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | The app crash distracts from the primary refund issue. |
| 3 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Refund-related vocabulary competes with food-quality terms. |
| 4 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | The app malfunction competes with the delivery-delay complaint. |
| 5 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Payment-related vocabulary competes with the account/address issue. |

### Error analysis

The misclassifications mainly occurred in tickets containing multiple complaints. In several cases, the classifier predicted a secondary complaint instead of the primary category. Vocabulary overlap between categories, such as refund and missing-item terms or delivery and app-related terms, contributed to these errors.

### Selected classifier for routing

The sentence-embedding PyTorch classifier was selected for Parts E and F because it achieved a higher test macro-F1 score of 0.9722 and made fewer errors than the TF-IDF logistic regression classifier.

### classify_ticket(text)

Implemented `classify_ticket(text)` in `src/text.py`. The function:
- Cleans incoming ticket text using `clean_text()`.
- Generates a 384-dimensional sentence embedding using `all-MiniLM-L6-v2`.
- Loads the trained PyTorch MLP model.
- Predicts the ticket category.
- Returns the predicted category and confidence score.

**Required test:**

Input:
`my order has not arrived and it is late`

Output:
`('late_delivery', 0.9977739453315735)`

The required prediction test passed.