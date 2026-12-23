# SMS Smishing Detector — ML Exhibition Project 1 (FINAL)

A machine learning system that reads an SMS and tells whether it is:

- **Ham** — a normal, safe message (green)
- **Spam** — unwanted advertising (amber)
- **Smishing** — a fraud SMS that tries to steal money or data (red)

Team of 4, Superior University — Machine Learning Exhibition,
Text Classification.

| Member | Work |
|---|---|
| Daniyal (Team Lead) | Dataset, research papers, final interface/demo |
| Aleena | Data graphs, text cleaning, TF-IDF features |
| Nadeem | Training the 4 models, tuning, best model |
| Maham | Results, poster and presentation slides |

Final interface design: **Design 5 — Charcoal Amber (improved)**,
approved by the team.

## Dataset

**SMS Phishing Dataset for Machine Learning and Pattern Recognition**
by Sandhya Mishra & Devpriya Soni (2022), Mendeley Data,
DOI: 10.17632/f45bkkt8pr.1

5,971 messages: 4,844 ham, 489 spam, 638 smishing.
Columns: `LABEL`, `TEXT`, `URL`, `EMAIL`, `PHONE`.
The file is in `data/Dataset_5971.csv`.

## Results (tested on 1,195 unseen SMS)

| Model | Accuracy | F1 (macro) |
|---|---|---|
| **Multinomial Naive Bayes (best)** | **96.90%** | **89.85%** |
| Linear SVM | 96.65% | 89.14% |
| Logistic Regression | 96.15% | 87.88% |
| Random Forest | 95.73% | 87.11% |

## How to run (Windows laptop, VS Code)

1. Unzip the project and open the folder in VS Code.
2. Open a terminal inside VS Code (Terminal → New Terminal).
3. First time only, install the libraries:

   ```
   py -3.10 -m pip install -r requirements.txt
   ```

4. Start the app:

   ```
   py -3.10 -m streamlit run app.py
   ```

   Or simply double-click `Run_SMS_Smishing_Detector.bat`.

5. The app opens in your browser. It works **offline** — no internet
   needed, safe for the exhibition hall.
6. To stop the app, press **Ctrl+C** in the terminal.

> **Important:** always use `py -3.10`, never plain `python`.
> Plain `python` on this laptop is version 3.7, which is too old and
> the app will not start with it.

> **If you see a pyarrow DLL error** while installing or starting:
> this app does not need pyarrow. Remove it and start again:
>
> ```
> py -3.10 -m pip uninstall -y pyarrow
> ```

## If the saved model does not load

The saved model (`model/best_model.joblib`) was trained on a newer
Python/scikit-learn. If the app shows a model loading error on your
laptop, re-train the model once on your own machine:

```
py -3.10 train_model.py
```

This trains the 4 classifiers again, tunes each one with 5-fold
cross-validation, prints the results, and saves a fresh best model
plus `model/results.json`. It takes a few minutes (Random Forest
tuning is the slow part). After that, start the app again.

## How it works (simple words)

1. **Clean** the SMS text (small letters, tidy spaces).
2. **TF-IDF** turns words and letter patterns into numbers.
3. **Hand-made features** check: link / email / phone number present,
   message length, digit count, capital letters, suspicious words
   (verify, account, prize…).
4. The **best model** predicts Ham, Spam or Smishing with a
   confidence %, a risk level (SAFE / CAUTION / DANGER), highlighted
   suspicious words, and the reasons behind the decision.

Because ham messages are 81% of the data, the models use
`class_weight="balanced"` (where supported) so the small spam and
smishing classes still get proper importance.

## Files

| File | Purpose |
|---|---|
| `app.py` | Final Streamlit demo interface (Charcoal Amber dashboard) |
| `train_model.py` | Training, tuning, evaluation, error analysis |
| `features.py` | Text cleaning + TF-IDF + hand-made features |
| `data/Dataset_5971.csv` | The dataset (5,971 SMS) |
| `model/best_model.joblib` | Saved best model |
| `model/results.json` | All metrics, top words, errors (app reads this) |
| `requirements.txt` | Libraries to install |
| `Run_SMS_Smishing_Detector.bat` | Double-click launcher |
