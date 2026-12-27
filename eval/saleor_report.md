# Does the AI get all the code it needs?

Ten plain-words questions about Saleor, each needing code from both the dashboard (TypeScript) and the
backend (Python). A question passes only if the prompt sent to the AI contains **every** piece it needs.
Finding the right file is not enough: the exact part of the file must be there.

| Search | Questions with all the code |
|:--|--:|
| `repository`: hybrid search in both projects, as used for FastAPI and Qdrant | 0/10 |
| `linked`: pick the operation, then follow it across | **7/10** |

The pass mark, 7 of 10, was set before anything was built.

| | Question | `repository` | `linked` |
|:--|:--|:--|:--|
| T1 | What happens when staff cancel an order, and does the reserved stock go back? | no | no: `actions.py` |
| T2 | When someone fulfills an order without enough stock, why does a warning appear, and can they continue anyway? | no | no: `OrderFulfillPage.tsx`, `order_fulfill.py` |
| T3 | If I delete a product that is still in a draft order, what happens to that order? | no | **yes** |
| T4 | Why can't I publish a product in a sales channel when it has no category? | no | **yes** |
| T5 | What does marking an order as paid do, and why does it fail without a billing address? | no | **yes** |
| T6 | Can staff grant a refund bigger than what the customer was charged? | no | **yes** |
| T7 | How does exporting products to a file work, and what creates the finished file? | no | **yes** |
| T8 | What gets checked before a draft order becomes a real order? | no | no: `draft_order_complete.py` |
| T9 | What happens when I add a video link to a product instead of uploading a picture? | no | **yes** |
| T10 | Is the customer emailed when staff change the tracking number? | no | **yes** |

The file named after "no" is the one the AI was not given.

## How it was run

- The questions and the code each one needs were written by reading Saleor's source, before indexing or
  searching anything ([`saleor_questions.json`](saleor_questions.json)).
- Six separate practice questions guided the work (5 of 6 at the end). The ten were run once, after the
  search was frozen. The same ten then gave 7/10 again through the finished app with the hosted database.
- Index: 5,926 pieces of code for orders, products, stock and payments, at the commits listed in the
  questions file. Prompt limit: 4,000 tokens for both searches.
- To repeat it, index the code as the README describes without `QDRANT_URL`, then run
  `python eval/run_saleor.py data test`.

## What it doesn't show

- Ten questions is a small sample, and the same person wrote the questions and the search.
- It checks the code that was found, not whether the written answer is right.
- `linked` makes one extra small AI call per question to pick the operation, so results can vary slightly.
