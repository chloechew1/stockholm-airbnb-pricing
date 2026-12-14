# Fair-price app: run and deploy

## What Streamlit is
Streamlit turns a Python script into a web page. Each `st.` line draws something
(`st.slider` makes a slider, `st.metric` a big number), and the whole script re-runs
whenever someone changes an input. No HTML or JavaScript needed.

## 1. Train the model (on your laptop, once)
From the repo root, with `listings.csv` in `data/`:
```bash
pip install streamlit joblib
python app/train_model.py
```
This prints the test error (it should be close to the notebook's ~867 SEK RMSE and
~20% median error) and writes `app/model/` and `app/requirements.txt`.

## 2. Run it locally
```bash
streamlit run app/app.py
```
A browser tab opens at http://localhost:8501. Try a few listings you know.
(The colour theme is in `.streamlit/config.toml` at the repo root.)

## 3. Put it online (free)
1. Commit and push `app/` (including `app/model/`, about 0.5 MB; the raw data stays out).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Repository `chloechew1/stockholm-airbnb-pricing`, branch `main`, main file `app/app.py`. Deploy.
4. Copy the URL into the top of the README and onto your resume.

If deployment fails with a model-loading error, the scikit-learn version differs:
`app/requirements.txt` pins the version you trained with, so leave that line as it is.
Free apps sleep after a few days without visitors; the first visit wakes it in about 30 seconds.
