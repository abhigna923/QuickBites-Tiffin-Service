# Returns and cancellation-data availability

## Finding

The sales extract does not support a cancellation root-cause analysis.

`Return_Flag` is a binary indicator (0 = not returned, 1 = returned). It is present on every row. It is not a reason.

No other column describes cancellations, rejections, refunds reasons, failed deliveries, or customer complaints.

## What was measured instead

- Transactions: 1000
- Returned transactions: 97
- Return rate: 9.7%

Return rate by category and channel is in `returns_by_category.csv`, `returns_by_channel.csv`, and `returns_analysis.png`.

These rates describe how often a recorded transaction is flagged as a return. They do not explain why an order was cancelled, and they were not used as a substitute for the missing reason field.

## Consequence for the milestone chart

A chart titled as a cancellation root-cause analysis would invent categories the client did not record. The delivered chart is a return-rate comparison, with the data gap stated in the title.
