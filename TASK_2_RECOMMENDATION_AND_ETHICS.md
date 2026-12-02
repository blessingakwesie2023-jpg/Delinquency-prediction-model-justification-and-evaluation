# Task 2: Predictive Insights, Recommendation and Responsible AI

## 1. Summary of Predictive Insights

The supplied workbook contains 500 accounts, of which 80 (16%) are labelled delinquent. The regularized logistic-regression model did not identify dependable risk patterns: on the held-out test set its ROC-AUC was 0.480, F1 was 0.216, and it correctly flagged only 8 of 20 delinquent accounts while incorrectly flagging 46 non-delinquent accounts. The majority-class baseline had 0.840 accuracy, although it detected no delinquencies. Five-fold cross-validation was also close to chance (mean ROC-AUC 0.521).

- **No defensible high-risk segment or key predictor emerged.** Average missed payments were 2.85 for delinquent accounts and 2.99 for non-delinquent accounts. Average credit utilization was 50.7% and 48.9%, respectively; delinquency rates across utilization quartiles were similar (13.6%–17.6%). These are descriptive associations, not evidence that either variable causes delinquency.
- **Collections implication:** Do not use this model or its scores to prioritize, restrict, or otherwise treat customers differently. Continue established policy-based handling of verified arrears and offer consistent, supportive repayment options. Reconsider predictive triage only after stronger validation.

| Key insight | Customer segment | Influencing variables | Potential impact |
|---|---|---|---|
| Current model does not reliably separate delinquent from non-delinquent accounts; no useful segment can be recommended. | All customers in this 500-account dataset; only 80 have delinquency labels. | Model inputs include missed payments, credit utilization and six monthly payment-history fields, but none provides dependable predictive separation in this evaluation. | Avoid false alarms and missed cases by not using model scores operationally; validate data and performance before considering a human-reviewed pilot. |

## 2. Recommendation Framework

**Restated Insight:** The model performs near chance and produces many false positives, so its predictions are not a safe basis for Collections prioritization.

**Proposed Recommendation:** Run a time-limited validation and service-improvement exercise using existing, verified arrears processes—not this model—to guide customer contact. Do not use model scores for credit limits, pricing, collections escalation, or denial of assistance.

- **Specific:** Collections should continue to use confirmed account status and existing approved procedures. In parallel, the model owner should verify the target definition and that all six monthly payment-history fields were available before the prediction date, then prepare a larger, representative, time-stamped dataset for out-of-time evaluation.
- **Measurable:** Success requires written verification of the target and timing of every model input, an independent time-separated test, and a report of ROC-AUC, precision, recall, calibration, error counts, and subgroup rates with group sizes. Set performance and fairness acceptance criteria before testing and record a documented go/no-go decision.
- **Actionable:** Data and model owners document feature timing and data quality; Risk/Compliance review performance and subgroup results; Collections retains human review and offers support based on verified arrears, independent of model score.
- **Relevant:** This approach addresses the current model’s weak discrimination (ROC-AUC 0.480; 46 false positives) while preserving fair, evidence-based customer support.
- **Time-bound:** Complete the data and target review within 30 days and the independent validation and governance decision within 90 days. Until approval, keep the model out of operational decisions.

**Justification and Business Rationale:** Acting on unreliable predictions could direct unnecessary collection contact to customers who are not delinquent and miss customers who need assistance. A controlled validation period limits that harm, gives the team evidence to decide whether predictive triage is useful, and avoids spending resources on an unproven model.

## 3. Ethical and Responsible AI Considerations

- **Fairness:** The model did not train on age, location, or employment status, but the holdout audit still showed unequal predicted-positive rates: 56.3% for employed versus 26.1% for self-employed customers, and 54.5% for New York versus 37.5% for Chicago. The employment groups had only 3–6 delinquent cases each and locations 2–6, so these gaps are unstable signals for investigation—not proof of discrimination or fair treatment. Employment status is also not a valid proxy for an individual’s ability or willingness to repay.
- **Explainability:** Logistic regression is relatively interpretable, and its inputs can be inspected. However, the weak performance means the model cannot provide a reliable reason to label any customer high risk; individual scores should not be presented as fact.
- **Responsible decisions and accountability:** Use verified arrears and established policy, with trained staff review and accessible ways for customers to query or correct account information. Keep a documented owner, approval gate, and monitoring plan before any future pilot.
- **Transparency and privacy:** Explain the purpose and limits of any future screening to affected staff and customers as appropriate. Use only necessary, accurate data, restrict access, and apply retention rules. Confirm that payment-history features precede the prediction period to prevent leakage.

**Conclusion:** This experimental model is not fit for operational deployment. Obtain stronger, time-separated evidence and complete performance and fairness review before reconsidering its use.
