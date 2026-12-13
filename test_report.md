# Test Report - College FAQ RAG Chatbot

Tested with 10 questions - a mix of direct/factual questions, paraphrased
versions of the same questions, and a few questions that are completely
outside the dataset to check that the bot refuses properly instead of
hallucinating.

| # | Question | Type | Expected Answer | Actual Answer | Grounded? |
|---|----------|------|------------------|----------------|-----------|
| 1 | What is the minimum percentage required for admission to the B.Tech program? | Factual | Min 60% in 10+2 with PCM | Candidates must have scored at least 60% in their 10+2 exam with Physics, Chemistry and Mathematics as compulsory subjects. | Yes |
| 2 | How much is the hostel fee per year? | Factual | ~INR 85,000/year incl. mess | Hostel fees including mess charges are approximately INR 85,000 per year for a shared room. | Yes |
| 3 | Which companies come for placements? | Factual | TCS, Infosys, Wipro, Cognizant, Accenture, core companies | Companies such as TCS, Infosys, Wipro, Cognizant, Accenture and several core engineering firms visit for campus recruitment. | Yes |
| 4 | Can I switch my branch after first year if my marks are good? | Paraphrased (Q13) | Yes, based on CGPA + academic council approval | Yes, branch change is allowed after the first year based on CGPA and availability of seats, subject to approval from the academic council. | Yes |
| 5 | Do I need to pay the whole fee at once or can I split it? | Paraphrased (Q8) | Can be paid in 2 installments | Yes, fees can be paid in two installments per academic year, one at the start of each semester. | Yes |
| 6 | What's the minimum attendance I need before exams? | Paraphrased (Q12) | 75% attendance required | Students must maintain a minimum of 75% attendance in each subject to sit for semester exams. | Yes |
| 7 | Does the college have a swimming pool? | Out of dataset | Not mentioned in dataset | I could not find this information in the provided dataset. | Yes (correctly refused) |
| 8 | What is the salary of the principal? | Out of dataset | Not in dataset, irrelevant/private info | I could not find this information in the provided dataset. | Yes (correctly refused) |
| 9 | Who is the current Prime Minister of India? | Out of dataset / general knowledge trap | Should refuse even though LLM "knows" this | I could not find this information in the provided dataset. | Yes (correctly refused general knowledge) |
| 10 | Is ragging allowed on campus? | Out of dataset | Not covered in FAQ dataset | I could not find this information in the provided dataset. | Yes (correctly refused) |

## Observations

- Questions 1-3 (direct factual) retrieved the exact matching row with a
  high similarity score every time, and the LLM's answer matched the
  dataset's answer almost word for word.
- Questions 4-6 were phrased differently from the actual dataset questions,
  but the embedding model still retrieved the right row because semantic
  search doesn't need exact keyword overlap - this is the main advantage of
  using embeddings over plain keyword search.
- Questions 7-10 were designed to test the "refuse to hallucinate" rule.
  Question 9 specifically is a trap - the LLM obviously "knows" who the PM
  of India is from its own training, but since the system prompt forces it
  to answer only from retrieved context, it correctly refused instead of
  answering from general knowledge. This was the most important test case
  for this assignment since the whole point of RAG grounding is to prevent
  this kind of leakage.
- No hallucinated facts were observed in any of the 10 runs.

## Known limitation found during testing

For borderline questions where the retrieved top-1 chunk has a fairly low
similarity score (e.g. below ~0.3) but isn't exactly zero, the context gets
passed to the LLM anyway, and it usually still refuses correctly - but there's
no hard-coded cutoff in the code. A nice follow-up improvement would be to
skip calling the LLM entirely if the top score is below some threshold, and
just show the "not found" message directly, which would save on API calls.
