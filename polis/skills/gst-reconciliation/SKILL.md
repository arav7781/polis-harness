---
name: gst-reconciliation
description: Playbook for GSTR-2B input tax credit (ITC) reconciliation of one supplier for one month - matching the purchase register against GSTR-2B, late filings carried via memory, and the result JSON. Synthetic data only.
---
# GSTR-2B ITC reconciliation (one supplier, one month)

**Synthetic data only.** Never put real taxpayer data (real GSTINs, invoices,
names) into this harness.

One task is one supplier (`gstin`) for one month (`period`, e.g. `2026-11`).
The payload is:

```json
{"gstin": "27ABCDE1234F1Z5", "period": "2026-11",
 "register": [{"inv": "INV-0012", "taxable": 10000.0, "igst": 1800.0, "cgst": 0.0, "sgst": 0.0}],
 "gstr2b":   [{"inv": "inv/12",   "taxable": 10000.0, "igst": 1800.0, "cgst": 0.0, "sgst": 0.0}]}
```

`register` is the business's purchase register; `gstr2b` is what the supplier
reported on the portal. Tax of a row = `igst + cgst + sgst`.

## Steps

1. **Read memory first.** `memory_get("gst/<GSTIN>/pending")` gives the
   supplier's pending map `{inv: {"period", "tax", "status"}}` and its
   version (missing key = empty map, version 0).
2. **Undo earlier attempts of this same month** so a retry gives the same
   answer: drop entries whose `period` equals this period, and turn entries
   with `cleared_in` equal to this period back into `pending`.
3. **Normalise invoice numbers** before matching: remove everything except
   letters and digits, upper-case, strip leading zeros from the number part.
   `inv/12`, `INV 0012`, `Inv-00012`, `INV12` all become `INV12`.
4. **Match each register row** to a 2B row with the same normalised number
   and label it:
   | label | rule | ITC |
   |---|---|---|
   | `matched` | same number exactly, taxable within 1.00, same tax head | now |
   | `matched_fuzzy` | same normalised number but spelled differently | now |
   | `amount_mismatch` | taxable differs by more than 1.00 | held |
   | `tax_head_mismatch` | IGST in one, CGST+SGST in the other | held |
   | `missing` | no 2B row | held, and add to pending |
   Check amount before tax head. Use each 2B row once.
5. **Late filings.** A `missing` row goes into pending:
   `{"period": <this period>, "tax": <row tax>, "status": "pending"}`.
   A 2B row that matched nothing in the register may be a late filing from an
   earlier month: if its normalised number equals a pending entry from an
   **earlier** period, set that entry to
   `{"status": "cleared", "cleared_in": <this period>}` (keep `period`, `tax`),
   add the invoice to `late_cleared` and its tax to `itc_late`.
6. **Totals must tie out:** `itc_now + itc_held` must equal the total tax of
   the register (to 0.01). If not, find the error; do not submit.
7. **Write the new pending map** with
   `memory_put("gst/<GSTIN>/pending", new_map, expected_version=<version read>,
   source={"task": <task id>, "period": <period>})`. On a conflict re-read,
   redo step 2 onward with the new value, and write again.
8. **Submit the result** (and journal the counts per label).

## Result JSON

Exactly these fields (the same as `polis.gst.reconcile()`):

```json
{"gstin": "27ABCDE1234F1Z5",
 "period": "2026-11",
 "labels": {"INV-0012": "matched_fuzzy", "INV-0013": "missing"},
 "itc_now": 1800.0,
 "itc_held": 540.0,
 "itc_late": 0.0,
 "late_cleared": []}
```

* `labels`: every register invoice (register spelling) to one label above.
* `itc_now`, `itc_held`, `itc_late`: rounded to 2 decimals.
* `late_cleared`: sorted list of the pending keys cleared this month.

The verifier checks the totals, every label against the source records and
that late filings were carried over. A result that does not tie out fails.

## Pitfalls

* Comparing raw invoice strings instead of normalised ones.
* Forgetting the pending map from earlier months (credit is lost).
* Clearing a pending entry from the **same** month.
* Writing memory without `expected_version`, or with a stale one.

## Shared definitions (Lex)

When the `lex_get` tool is available, call `lex_get("gst/classify")` before labelling. It pins the governed rules for this task, and the verifier checks your labels with the same versions. If a rule looks wrong, propose a fix with `lex_propose` instead of working around it.
