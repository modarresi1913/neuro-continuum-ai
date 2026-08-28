# Neuro-Continuum Demo

This is an interactive Streamlit demo for the Neuro-Continuum research prototype.

## Run

```bash
pip install -e ".[demo]"
streamlit run demo/app.py
```

## What it shows

The demo lets you manipulate synthetic interaction signals (typing dynamics,
message-level features, optional wearable context) and observe, in real time:

- The estimated latent interaction state (6 probabilistic dimensions)
- The confidence of the estimator
- The router's selected policy mode
- The generated response from the corresponding expert
- The reason for the adaptation (transparency note)

## Critical disclaimer

Every number shown in the demo is a **probabilistic estimate** of a
*behavioural* latent state. It is **NOT a medical diagnosis**, **NOT a
neurological measurement**, and **NOT a hormonal readout**.

The display uses the word **ESTIMATE** deliberately — never **DIAGNOSIS**.

## User agency

The sidebar includes a "User override" selector that lets you force the
system into `standard`, `full`, or `minimal` mode regardless of what the
estimator thinks. This is non-negotiable: the user always has the final say.
