# Censor-aware Peptide Models

Training on reported concentration bounds made the peptide model violate fewer of those bounds. Its likelihood and error on exact measurements both got worse.

![Performance by held-out peptide assay source](results/source-transfer.png)

| Training objective | Held-out observation NLL | Exact-only log10 MIC RMSE | Predicted mean outside a reported bound |
|---|---:|---:|---:|
| Endpoint Gaussian | 1.107 | 0.773 | 67.9% |
| Censor-aware likelihood | 1.195 | 1.425 | 45.1% |

I first compared treating bounds as endpoints with fitting them as bounds. The model respected more of the bounds, but the paper-resampling interval for the likelihood difference spanned zero.

## Limits

The peptide table contains 11 papers and does not harmonize assay conditions or chemistry. The separate hERG experiment improved likelihood in all three splits and worsened exact-value RMSE. It uses a different endpoint.

[Methods, results and reproduction commands](docs/reproduce.md)

Built with AI assistance.
