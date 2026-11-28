# Presentation

`Booking_Experimentation_Platform_End_to_End.pptx` is a 39-slide deck covering:

- **Documentation:** problem and design, the nine-stage flow at a glance, architecture, how to run and serve it.
- **Stage by stage (0 to 8):** stage metrics and at least two worked examples per stage, each with a PASS / FLAG verdict.
- **Model comparison:** every model family, frequentist vs Bayesian, error-control procedures, bandits, 10 CATE models on two tasks, accuracy vs cost, and the winner at each stage.
- **Metrics:** overall, flow-level and stage-level.
- **Story:** eight scenes told with real Streamlit screenshots of the end-to-end tab, then the findings, caveats and next steps.

Every number is read from `outputs/results_summary.json` or computed by `src/evaluation/e2e_flow.py`; nothing is typed in by hand.

Rebuild after re-running the pipeline and refreshing the screenshots:

```
python run_all.py
python presentation/build_deck.py
```

`assets/` holds the cropped screenshots used on the story slides. Charts and tables in the deck are native and editable.
