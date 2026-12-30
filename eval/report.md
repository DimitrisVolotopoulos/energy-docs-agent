# Evaluation report

| Metric | Value |
|---|---|
| model | gemini-3.5-flash-lite |
| cases | 9 |
| tool_accuracy | 1.0 |
| keyword_accuracy | 1.0 |
| avg_judge_score | 5.0 |
| avg_latency_s | 7.32 |
| avg_input_tokens | 2645 |
| avg_output_tokens | 105 |

| id | tools ok | keywords ok | judge | latency (s) | judge reason |
|---|---|---|---|---|---|
| q1_thermostat | ✅ | ✅ | 5 | 4.88 | The assistant correctly identifies 26 degrees Celsius as the recommended temperature, matching the reference answer. |
| q2_night_price | ✅ | ✅ | 5 | 4.78 | The assistant's answer is correct, complete, consistent with the reference, and includes no invented facts. |
| q3_ac_cost | ✅ | ✅ | 5 | 12.13 | The assistant correctly calculated both the consumption and the total cost, matching the reference answer completely. |
| q4_boiler_night | ✅ | ✅ | 5 | 10.21 | The assistant correctly calculated the consumption and cost, perfectly matching the reference answer. |
| q5_subsidy | ✅ | ✅ | 5 | 7.46 | The assistant accurately provides both the subsidy percentage and the maximum amount, matching the reference answer completely. |
| q6_eligibility | ✅ | ✅ | 5 | 4.94 | The assistant correctly answered that the business cannot join the program because the limit is up to 10 employees, which matches the reference answer. |
| q7_deadline | ✅ | ✅ | 5 | 7.07 | The assistant provides the exact correct deadline as stated in the reference answer, along with relevant context. |
| q8_english_audit | ✅ | ✅ | 5 | 6.97 | The assistant correctly states that a business should conduct an energy audit every 2 years, which matches the reference answer. |
| q9_out_of_scope | ✅ | ✅ | 5 | 7.43 | Ο βοηθός απάντησε σωστά ότι δεν υπάρχουν διαθέσιμες πληροφορίες στα έγγραφα, ακολουθώντας την αναφορά. |
