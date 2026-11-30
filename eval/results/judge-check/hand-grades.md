# Hand check of the LLM judge: grades

Grader: Abdullah Rafiq, from `blind.md`, before reading the judge's answers in `judgments.json`.
Model: gpt-5.4-mini. The five were picked by the rule in `scripts/judge_sample.py` (fixed seed:
two accepted, one downgraded, two rejected), not chosen by hand.

| Case | Requirement, claimed verdict | Quote (shortened) | Hand grade | Judge | Answer key |
|---|---|---|---|---|---|
| 1 | R5 executive communication, partial | "Organized quarterly all-hands meetings for 80 employees" | supported | reject | missing |
| 2 | R2 advanced SQL, met | "Wrote PostgreSQL window-function joins across order, refund, and inventory tables" | supported | downgrade to partial | met |
| 3 | R3 Tableau or Power BI dashboards, partial | "...interactive Qlik screens showing pipeline health by region" | supported | reject | met |
| 4 | R4 A/B tests, met | "Ran A/B testing for pricing and onboarding flows, reporting lift with statistical significance" | supported | supported | met |
| 5 | R2 advanced SQL, met | "Wrote complex SQL queries with window functions and CTEs..." | supported | supported | met |

- Hand grade and judge agree: **2 of 5 (40%)**.
- Against the answer key: hand grades 4 of 5, judge 3 of 5. The hand grade was too generous on
  case 1 (an all-hands meeting for employees is not communication with executives). The judge
  was too strict on cases 2 and 3; case 3 is the same Qlik-for-Tableau rejection as INC-007,
  although "dashboards" and "data visualization" are listed equivalents.
