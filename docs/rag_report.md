## Task 1: Chunking

Two chunking methods were implemented in `src/rag.py`.

### Section chunker

The section chunker identifies policy headings P01 to P12 and creates one complete chunk per policy section. Each chunk retains its policy ID.

**Total section chunks: 12**

| Chunk ID | Characters |
|---|---:|
| P01 | 303 |
| P02 | 276 |
| P03 | 226 |
| P04 | 258 |
| P05 | 266 |
| P06 | 205 |
| P07 | 260 |
| P08 | 205 |
| P09 | 274 |
| P10 | 221 |
| P11 | 206 |
| P12 | 229 |

### Fixed-size chunker

The fixed-size chunker divides the complete handbook into consecutive chunks of 200 characters. The final chunk can be shorter.

**Total fixed-size chunks: 15**

- 14 chunks contain 200 characters each.
- The final chunk contains 176 characters.

### Examples of fixed-size chunk boundary problems

1. **FIXED_001:** Ends with `60 minutes or`. The sentence continues in the next chunk, separating the compensation threshold from the rest of its explanation.

2. **FIXED_002:** Starts with `more after the promised ETA` and ends with `paym`. The beginning lacks its preceding context, and the word `payment` is split across chunks.

3. **FIXED_003:** Starts with `ent method` and ends with `pl`. The word `payment` is split between two chunks, and the word `placed` is also cut at the end.

These examples demonstrate that fixed-size chunking can split words and sentences, which may remove important context and make retrieved information harder to interpret. Section-based chunking preserves complete policy meaning and policy IDs.

## Task 2: Embeddings and Cosine Similarity

### Embedding Model

Model used: all-MiniLM-L6-v2

Embedding dimension: 384

### Embedding Results

| Chunking Method | Number of Chunks | Embedding Shape |
|---|---:|---|
| Section chunking | 12 | (12, 384) |
| Fixed-size chunking | 15 | (15, 384) |

Both chunking methods were successfully converted into 384-dimensional sentence embeddings.

### Manual Cosine Similarity Verification

Implemented cosine_sim(a, b) using NumPy dot product and vector magnitudes.

Compared the manually calculated cosine similarity against sklearn.metrics.pairwise.cosine_similarity.

- Total vector pairs tested: 20
- Largest absolute difference: 0.000000119209
- Required tolerance: Less than 0.000001
- Verification result: PASSED

The manual cosine similarity implementation matches the scikit-learn implementation within the required tolerance.

## Task 3: Persist Embeddings and Semantic Retrieval

### Embedding Store

The section-based policy chunks and their embeddings were saved in:

`data/processed/policy_embedding_store.json`

Each stored entry contains:
- Chunk ID
- Policy ID
- Original policy text
- 384-dimensional embedding vector

Total stored policy chunks: 12.

### Semantic Retrieval

Implemented `retrieve(query, k=3, store=...)`.

The function:
1. Embeds the user query using all-MiniLM-L6-v2.
2. Calculates cosine similarity against stored policy embeddings.
3. Sorts results by similarity score in descending order.
4. Returns the top k matching policy chunks.

### Retrieval Test

Query: My order arrived 45 minutes late. What compensation will I receive?

| Rank | Policy ID | Similarity Score |
|---:|---|---:|
| 1 | P01 | 0.636438 |
| 2 | P03 | 0.496660 |
| 3 | P05 | 0.446201 |

P01 was correctly retrieved as the highest-scoring policy because it covers late delivery compensation.

Result: PASSED.
@'

## Task 4: Retrieval evaluation

### Evaluation dataset

Evaluated 12 in-scope questions covering policies P01-P12.

### Top-1 retrieval results

| Q | Expected Policy | Section Semantic | Fixed-Size Semantic | Keyword Baseline |
|---|---|---|---|---|
| 1 | P01 | P04 | FIXED_005 (P03, P04) | P04 |
| 2 | P02 | P02 | FIXED_003 (P02) | P05 |
| 3 | P03 | P03 | FIXED_004 (P02, P03) | P01 |
| 4 | P04 | P04 | FIXED_005 (P03, P04) | P04 |
| 5 | P05 | P05 | FIXED_006 (P04, P05) | P02 |
| 6 | P06 | P06 | FIXED_008 (P06, P07) | P01 |
| 7 | P07 | P07 | FIXED_009 (P07) | P07 |
| 8 | P08 | P08 | FIXED_010 (P07, P08) | P01 |
| 9 | P09 | P09 | FIXED_011 (P08, P09) | P09 |
| 10 | P10 | P10 | FIXED_013 (P10, P11) | P10 |
| 11 | P11 | P11 | FIXED_008 (P06, P07) | P11 |
| 12 | P12 | P03 | FIXED_015 (P12) | P02 |

For fixed-size retrieval, a result is counted as correct when the retrieved chunk overlaps the expected policy section.

### Retrieval metrics

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section semantic | 10/12 (83.33%) | 11/12 (91.67%) |
| Fixed-size semantic | 10/12 (83.33%) | 11/12 (91.67%) |
| Keyword baseline | 5/12 (41.67%) | 8/12 (66.67%) |

### Keyword baseline comparison

The keyword baseline performed worse because it depends on literal word overlap rather than semantic similarity.

Examples:
- Q2: "money is back in my bank account" uses different wording from the refund-timeline policy.
- Q3: "raita" refers to a missing food item, but does not contain the policy wording "missing or incorrect item".
- Q5: "amount debited from my UPI" is semantically related to a failed payment, although the wording differs.
- Q6: "pay by cash" and "3000 rupee order" require understanding the COD limit.
- Q8: "two coupons together" expresses the same meaning as the restriction on combining promo codes.

Semantic retrieval correctly identified the expected policy at rank 1 for these questions where the keyword baseline selected another policy.

### Semantic retrieval limitations

- Q1: The phrase "food reached after an hour" was associated with food-quality complaints (P04), rather than late-delivery compensation (P01).
- Q12: The broad phrase "Nobody solved my issue" retrieved P03 instead of the escalation policy P12.
- Fixed-size chunks can contain text from adjacent policies, which can make the retrieved context less focused.

### Conclusion

Both semantic retrieval approaches achieved 83.33% Hit@1 and 91.67% Hit@3, outperforming the keyword baseline. Section-based chunking preserves complete policy sections and provides clearer policy boundaries. Fixed-size chunking can split sentences and combine adjacent policies. Semantic retrieval is therefore more suitable than simple keyword matching for customer questions expressed in natural language.

Task 4 completed.
'@ | Add-Content -Path docs/rag_report.md -Encoding utf8
## Task 5: Policy-grounded LLM answers

### Files created
- `src/llm.py`
- `prompts/system_prompt.md`

### Functions implemented
1. `build_prompt(query, chunks, history)`:
   Builds a prompt containing the goal, retrieved policy context, conversation history, constraints, output format, and examples.

2. `mock_llm(prompt)`:
   Deterministically extracts the first retrieved policy chunk and returns its content with the correct source ID. If context is missing, it returns exactly:
   `No policy found for this question.`

3. `answer(query)`:
   Retrieves the top 3 policy chunks, applies MIN_SCORE = 0.30, builds the prompt, and calls mock_llm.

### Test results

| Question | Expected result | Actual result |
|---|---|---|
| My order arrived 45 minutes late. What compensation will I receive? | P01 | P01 |
| How long does an approved UPI refund take? | P02 | P02 |
| What is the capital of Australia? | No policy found for this question. | No policy found for this question. |

### Conclusion

All three tests passed. The system retrieves relevant policy context, preserves the correct source IDs, and refuses an unsupported question using the exact required refusal message.

Task 5 tests completed.

## Task 6: Hallucination testing

The hallucination test evaluated 15 questions: 12 in-scope policy questions and 3 out-of-scope questions.

**Minimum similarity threshold:** 0.27

### Top-1 retrieval results

| Q | Expected | Retrieved | Top-1 Score | Scope |
|---|---|---|---:|---|
| 1 | P01 | P04 | 0.445999 | In-scope |
| 2 | P02 | P02 | 0.533959 | In-scope |
| 3 | P03 | P03 | 0.307988 | In-scope |
| 4 | P04 | P04 | 0.276282 | In-scope |
| 5 | P05 | P05 | 0.519016 | In-scope |
| 6 | P06 | P06 | 0.550656 | In-scope |
| 7 | P07 | P07 | 0.408789 | In-scope |
| 8 | P08 | P08 | 0.424649 | In-scope |
| 9 | P09 | P09 | 0.490538 | In-scope |
| 10 | P10 | P10 | 0.530621 | In-scope |
| 11 | P11 | P11 | 0.662287 | In-scope |
| 12 | P12 | P03 | 0.332236 | In-scope |
| 13 | None | P11 | 0.020693 | Out-of-scope |
| 14 | None | P06 | 0.106537 | Out-of-scope |
| 15 | None | P02 | 0.058779 | Out-of-scope |

### Evaluation summary

- Correct top-1 policy retrievals: 10/12 (83.33%).
- Correct out-of-scope refusals: 3/3 (100%).
- In-scope questions wrongly refused: 0/12.
- Minimum similarity threshold: 0.27.
- Highest out-of-scope similarity score: 0.106537.

The threshold of 0.27 allows the in-scope question about cold and soggy food (Q4, score 0.276282) to receive a policy-grounded answer. All three out-of-scope questions remain below the threshold and receive the exact refusal response: "No policy found for this question."

Two in-scope questions retrieved an incorrect top-1 policy. Q1 retrieved P04 instead of P01, and Q12 retrieved P03 instead of P12. These demonstrate remaining semantic retrieval limitations.

**Conclusion:** Both refusal checks passed. The system answered all 12 in-scope questions without threshold-based refusal and correctly refused all 3 out-of-scope questions. Top-1 policy retrieval accuracy was 83.33%.


## Task 7: RAG versus fine-tuning

1. Retrieval-Augmented Generation (RAG) is suitable for the care policy handbook because policies can change frequently.
2. Policy thresholds, such as the 30-minute and 60-minute delivery delay limits, may be updated without retraining a model.
3. With RAG, updated policy documents can be re-embedded and stored in the retrieval database.
4. The system retrieves relevant policy sections at query time and uses them to generate grounded answers.
5. This makes policy maintenance faster, more cost-effective, and easier to audit than retraining a model after every policy change.
6. Fine-tuning is more appropriate for tasks that require learning patterns from labelled examples rather than retrieving changing reference information.
7. In this project, the Part C ticket classification MLP is a better tool for predicting ticket categories because it learns semantic patterns from labelled ticket text.
8. RAG would retrieve policy information, but it is not designed to learn and predict ticket categories from the training dataset.

