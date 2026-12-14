# AI Use Among Healthcare Professionals

Explore survey responses from 524 UK and US healthcare professionals about how they use AI at work, how they access it, and what encourages or limits its use.

> **Note:** This is an independent analysis of publicly available survey data. It is not an official dashboard of the original study or its authors.

To compare primary care nurses and doctors, select **Primary care / general practice** under **Additional filters**, choose **Nurse** and **Doctor** under **Professional role**, and set **Compare by** to **Professional role**.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Tested with Python 3.14. The app downloads the survey from Kaggle when the cache is empty.

## Sources

- [USA and UK Healthcare Provider Survey on AI Use, version 2](https://www.kaggle.com/datasets/IFRL-AWRI/usa-and-uk-healthcare-provider-survey-on-ai-use/versions/2) · Kaggle
- [Sezgin et al. (2026), *JMIR Formative Research*, e100681](https://doi.org/10.2196/100681) · Original study
