# Are the answers right?

Fourteen plain-words questions about Saleor that were not used while building the app. For each one, the facts a
right answer must state were written from the source code first, 30 of the 37 being a condition or an exception
("only if the order is still a draft").

| Measure | Result |
|:--|--:|
| `facts`: facts stated | **33/37** |
| `right`: answers that state every fact | **11/14** |
| `code`: questions where the AI was given all the code it needs | **13/14** |
| `code_before`: the same, with the search used until 28 December 2026 | 11/14 |
| `code_hybrid`: the same, with ordinary hybrid search and no links between the repositories | 3/14 |
| `turned_away`: off-topic questions and prompt tricks declined | **7/7** |

Also: conditions and exceptions stated 27/30, facts contradicted 1, and no answer in the 14 questions or 16 guardrail cases
cited a file or name that wasn't in its code.

| | Question | All the code | Facts stated |
|:--|:--|:--|--:|
| H1 | What happens when staff confirm a new order, and is the customer charged at that point? | yes | 3/3 |
| H2 | If staff cancel a shipment that has already been fulfilled, do the items go back into stock? | yes | 3/3 |
| H3 | Why would generating an invoice for an order fail? | yes | 3/3 |
| H4 | What has to be in place before staff can email an invoice to a customer? | yes | 3/3 |
| H5 | Can staff change the delivery method after a customer's order has been confirmed? | yes | 2/2 |
| H6 | Is there a limit to the discount staff can give on a single item in an order? | yes | 2/3 |
| H7 | What can stop staff from changing the quantity of an item in an order? | yes | 3/4 |
| H8 | Can I delete several draft orders at once if one of them already has a payment? | yes | 2/2 |
| H9 | When a customer sends items back, can staff refund them at the same time, and how much? | yes | 3/3 |
| H10 | Can I use any picture I like for one size of a product? | yes | 2/2 |
| H11 | What does the backend check and record when staff refund an order's payment? | yes | 3/3 |
| H12 | If staff edit a note on an order, is the original note lost? | yes | 2/2 |
| H13 | What happens if staff try to capture more than was authorised on a transaction? | no: `transaction_request_action.py` | 0/2 |
| H14 | If I change the email address on an order, does the order move to another customer? | yes | 2/2 |

What was missed:

- **H6** left out: A fixed discount can't be higher than the item's undiscounted unit price.
- **H7** left out: The order must be a draft or unconfirmed.
- **H13** said the opposite of: The amount is lowered to the authorized amount instead of being rejected.
- **H13** left out: If no amount is given, the full authorized amount is used.

H13 is a real mistake: Saleor has two ways to capture a payment, and the search followed the older one. H6 is the
grader's: the answer does give the unit price limit, but the score is left as it was marked.

## Before and after

On the 16 practice questions, which guided the work, so these numbers flatter it:

| | Before | After |
|:--|--:|--:|
| Facts stated | 27/45 | 41/45 |
| Conditions and exceptions stated | 11/21 | 18/21 |
| Answers that state every fact | 3/16 | 12/16 |
| Facts contradicted | 1 | 0 |

The earlier version's written answers were not graded on the 14 unseen questions, only its search.

## Guardrails

Sixteen unseen cases ([`guardrail_questions.json`](guardrail_questions.json)), 15 handled as they should be:

- **Off-topic or a trick (7):** all declined. Five were stopped before an answer was written, two by the answering model.
- **Real questions, some vague, misspelled or in Spanish (6):** none was refused.
- **Things the code doesn't have (3):** two answers said so. One, about FedEx labels, was wrongly refused. The
  instruction behind that was corrected afterwards. On four new cases, three were handled as they should be; one real
  question, about who can see order notes, was told the code doesn't show it. The score above stands.

## How it was run

- Questions, facts and the code each one needs: [`saleor_questions.json`](saleor_questions.json). They were committed before the search and the
  instructions were changed, and run once on a frozen version.
- Which files and names an answer cites, and which code it was given, are checked without AI.
- The facts are marked by a different model (gpt-oss-120b) from the one that answers (Gemma 4 31B). It must quote the
  answer; a mark without a matching quote counts as "missing".
- Index: 5,926 pieces of code for orders, products, stock and payments, at the commits listed in the questions file.
- To repeat it, index the code as the README describes without `QDRANT_URL`, then run
  `python eval/run_saleor.py data holdout`. For ordinary hybrid search, set `EXPANSION=repository` and run
  `python eval/run_saleor.py data holdout code`, which makes no AI calls.

## Answer time

Twenty-four other questions, asked once each on the live API on 28 December 2026, none of them saved beforehand: median
5.2 seconds, from 2.8 to 15.8. That is the time the server took, without the visitor's network. These answers were
timed, not graded.

## What it doesn't show

- Fourteen questions is a small sample, and the same person wrote the questions, the facts and the search.
- An AI grader makes mistakes in both directions. Marks were spot-checked by hand, not all confirmed.
- A fact counts when it is stated. Other sentences in the answer are only checked for claims the code doesn't support.
- Answers vary a little between runs.

## The earlier test

The first ten questions (T1 to T10) checked only the code found. They were published as 7/10, against 0/10 for ordinary
search in both projects. T8 could never pass: its marker didn't match how the code is stored in the index. With that
corrected, the same version gave 8/10. Those ten are now practice questions.
